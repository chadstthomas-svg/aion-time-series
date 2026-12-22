#!/usr/bin/env python3
"""Phase 10B Sharded Worker: fev-bench (100 tasks x 5 sizes) with Lite_p9, S7_nocov, S7_v2 (DOF-aware + cov-protected)."""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from p115_common import (
    is_subdaily_freq,
    build_aion106_predictor,
    MAX_INPUT_LEN,
    PARAM_CAPS,
    PROTOCOL_FILE,
    SIZES_ALL,
    check_safe_log_transform,
    check_seasonal_unweighted,
    compute_family_router_v3,
    compute_val_mase,
    enforce_monotonic,
    fit_logmase_horizon_binned,
    fit_s7_eb,
    fit_s7_eb_v2,
    freq_rule,
    freq_to_period,
    pool_task_list,
    resolve_ckpt_dir,
    safe_needs_differencing,
    task_slug,
)
from p115_models import (
    build_c2_array_predictor,
    build_fm25_predictor,
    build_fs_predictor,
    build_t0_predictors,
    build_toto2_predictor,
    make_stat_fns,
)
from score_attention_publisher import PublisherPredictor
from score_task import fev_metrics

FEV_TASKS_YAML = Path("/bench/vendor/fev/benchmarks/fev_bench/tasks.yaml")


def build_fev_h_indices(fev_inputs: list[dict]) -> list[np.ndarray]:
    h_indices = []
    for w_in in fev_inputs:
        H = int(w_in["H"])
        n_rows = int(len(w_in["item_ids_order"]) * len(w_in["target_columns"]) * H)
        h_idx = np.empty(n_rows, dtype=np.int64)
        arange_h = np.arange(H, dtype=np.int64)
        for pos in w_in["df_idx_groups"].values():
            h_idx[pos] = arange_h
        h_indices.append(h_idx)
    return h_indices


def pool_fev_windows_hweights(experts_windows: list[list[np.ndarray]], w_hk: np.ndarray, h_indices: list[np.ndarray]) -> list[np.ndarray]:
    from p115_common import _cdfmix_chunk
    active_idx = [k for k in range(len(experts_windows)) if float(np.max(w_hk[:, k])) > 1e-4]
    if not active_idx:
        return [enforce_monotonic(w, "fev_pool_empty") for w in experts_windows[0]]
    if len(active_idx) == 1:
        k0 = active_idx[0]
        return [enforce_monotonic(w, "fev_pool_single") for w in experts_windows[k0]]
    w_sub = np.asarray(w_hk[:, active_idx], dtype=np.float64)
    w_sub = w_sub / np.maximum(np.sum(w_sub, axis=1, keepdims=True), 1e-12)
    out_windows = []
    for w_idx, h_idx in enumerate(h_indices):
        N = int(h_idx.shape[0])
        if N == 0:
            out_windows.append(experts_windows[active_idx[0]][w_idx].copy())
            continue
        qs_flat = np.stack([enforce_monotonic(experts_windows[k][w_idx], "fev_pool_in") for k in active_idx], axis=1).astype(np.float64)
        w_flat = w_sub[h_idx]
        pooled = np.empty((N, 9), dtype=np.float32)
        for start in range(0, N, 20000):
            end = min(start + 20000, N)
            pooled[start:end] = _cdfmix_chunk(qs_flat[start:end], w_flat[start:end])
        out_windows.append(enforce_monotonic(pooled, "fev_pool_out"))
    return out_windows


class Chronos3Fev10BRunner(PublisherPredictor):
    def __init__(self, spec, parent, adapter, device):
        super().__init__(spec, parent, adapter, device)
        self.size = getattr(self, "size", spec["size"])

    def _predict_df_oom(self, past_df, *, future_df, id_column, timestamp_column, target, prediction_length, quantile_levels, batch_size, context_length, cross_learning, min_batch_size=1, **kw):
        cur_bs = max(int(min_batch_size), int(batch_size))
        while True:
            try:
                return self.pipeline.predict_df(
                    past_df, future_df=future_df, id_column=id_column, timestamp_column=timestamp_column,
                    target=target, prediction_length=prediction_length, quantile_levels=quantile_levels,
                    batch_size=cur_bs, context_length=context_length, cross_learning=cross_learning, **kw,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > int(min_batch_size):
                    torch.cuda.empty_cache()
                    cur_bs = max(int(min_batch_size), cur_bs // 2)
                    continue
                raise

    def predict_fev_df_with_p1g(self, past_df, future_df, target_columns, H, quantile_levels, eff_bs, num_variates, id_col, ts_col, w_freq):
        q_cols = [str(lvl) for lvl in quantile_levels]
        w_period = freq_to_period(w_freq)
        w_rule = freq_rule(w_freq)
        df0 = self._predict_df_oom(
            past_df, future_df=future_df, id_column=id_col, timestamp_column=ts_col,
            target=target_columns, prediction_length=H, quantile_levels=quantile_levels,
            batch_size=eff_bs, context_length=self.context_length,
            cross_learning=self.cross_learning, min_batch_size=num_variates,
        )
        q0 = df0[q_cols].to_numpy(dtype=np.float32)
        df_idx_groups = df0.groupby([id_col, "target_name"], sort=False).indices
        if self.size != "large":
            return df0, q0, q0.copy(), df_idx_groups

        item_groups = past_df.groupby(id_col, sort=False).indices
        col_raw = {col: past_df[col].to_numpy(dtype=np.float32) for col in target_columns}
        log_arrs = {col: col_raw[col].copy() for col in target_columns}
        seas_arrs = {col: col_raw[col].copy() for col in target_columns}
        log_meta, seas_meta = {}, {}
        for item_id, idx in item_groups.items():
            for col in target_columns:
                y = col_raw[col][idx]
                z, lm = check_safe_log_transform(y)
                if lm is not None:
                    log_arrs[col][idx] = z
                    log_meta[(item_id, col)] = lm
                res, sm = check_seasonal_unweighted(y, w_period, H, rule=w_rule)
                if sm is not None:
                    seas_arrs[col][idx] = res
                    seas_meta[(item_id, col)] = sm
        del col_raw

        q_log_raw = None
        if log_meta:
            past_log = past_df.copy()
            for col in target_columns:
                past_log[col] = log_arrs[col]
            df_log = self._predict_df_oom(
                past_log, future_df=future_df, id_column=id_col, timestamp_column=ts_col,
                target=target_columns, prediction_length=H, quantile_levels=quantile_levels,
                batch_size=eff_bs, context_length=self.context_length,
                cross_learning=self.cross_learning, min_batch_size=num_variates,
                clip_nonnegative=False, snap_integers=False,
            )
            q_lr = df_log[q_cols].to_numpy(dtype=np.float32)
            q_log_raw = q0.copy()
            for (item_id, col), pos in df_idx_groups.items():
                meta = log_meta.get((item_id, col))
                if meta is not None:
                    m, s, z_max, nonneg, is_int = meta
                    qi = m + s * np.expm1(np.clip(q_lr[pos], -2.0, min(z_max + 2.0, 15.0)))
                    if nonneg: qi = np.maximum(qi, 0.0)
                    if is_int: qi = np.round(qi)
                    q_log_raw[pos] = qi

        q_seas_raw = None
        if seas_meta:
            past_seas = past_df.copy()
            for col in target_columns:
                past_seas[col] = seas_arrs[col]
            df_seas = self._predict_df_oom(
                past_seas, future_df=future_df, id_column=id_col, timestamp_column=ts_col,
                target=target_columns, prediction_length=H, quantile_levels=quantile_levels,
                batch_size=eff_bs, context_length=self.context_length,
                cross_learning=self.cross_learning, min_batch_size=num_variates,
                clip_nonnegative=False, snap_integers=False,
            )
            q_sr = df_seas[q_cols].to_numpy(dtype=np.float32)
            q_seas_raw = q0.copy()
            for (item_id, col), pos in df_idx_groups.items():
                meta = seas_meta.get((item_id, col))
                if meta is not None:
                    s_fut, nonneg, is_int = meta
                    qs = q_sr[pos] + s_fut
                    if nonneg: qs = np.maximum(qs, 0.0)
                    if is_int: qs = np.round(qs)
                    q_seas_raw[pos] = qs

        q1g = q0.copy()
        for (item_id, col), pos in df_idx_groups.items():
            hl, hs = (item_id, col) in log_meta, (item_id, col) in seas_meta
            if hl and hs:
                q1g[pos] = 0.50 * q0[pos] + 0.25 * q_log_raw[pos] + 0.25 * q_seas_raw[pos]
            elif hl:
                q1g[pos] = 0.70 * q0[pos] + 0.30 * q_log_raw[pos]
            elif hs:
                q1g[pos] = 0.70 * q0[pos] + 0.30 * q_seas_raw[pos]
        return df0, q0, enforce_monotonic(q1g, "P1g_fev"), df_idx_groups


def build_multi_cut_val_fold(past_df, future_df, target_columns, id_col, ts_col, H, num_variates, eff_bs, quantile_levels, w_freq, task):
    item_groups = past_df.groupby(id_col, sort=False).indices
    item_ids_order = list(item_groups.keys())
    col_raw = {col: past_df[col].to_numpy(dtype=np.float32) for col in target_columns}
    min_len = min(len(item_groups[iid]) for iid in item_ids_order)
    H_val = min(H, max(1, min_len // 3))
    cand_ids = [iid for iid in item_ids_order if len(item_groups[iid]) >= H_val + 16]
    if not cand_ids:
        return {"suite": "fev-bench", "H_val": 0, "n_val": 0, "n_items_orig": 0, "freq": str(w_freq or ""), "period": int(freq_to_period(w_freq)), "ctx": [], "y_true": []}

    n_cand = len(cand_ids)
    offsets = [1]
    if n_cand < 8:
        offsets = [1, 2, 3, 4, 5, 6]
    elif n_cand < 32:
        offsets = [1, 2, 3, 4]

    if n_cand > 64:
        stride = max(1, n_cand // 64)
        cand_ids = cand_ids[::stride][:64]

    val_past_parts, val_fut_parts = [], []
    val_ctx, val_true, sel_ids = [], [], []
    fut_cols = [c for c in future_df.columns if c in past_df.columns] if future_df is not None else []

    for off in offsets:
        for iid in cand_ids:
            idx = item_groups[iid]
            L = len(idx)
            end_true = L - (off - 1) * H_val
            end_ctx = L - off * H_val
            if end_ctx < 16:
                continue
            y_full = np.stack([col_raw[col][idx] for col in target_columns], axis=0)
            ctx_arr = y_full[:, :end_ctx][:, -MAX_INPUT_LEN:]
            true_arr = y_full[:, end_ctx:end_true]
            if not np.isfinite(ctx_arr).any(axis=-1).all() or not np.isfinite(true_arr).any(axis=-1).all():
                continue
            vid = f"{iid}" if off == 1 else f"{iid}__cut{off}"
            p_df = past_df.iloc[idx[:end_ctx]].copy()
            p_df[id_col] = vid
            val_past_parts.append(p_df)
            if future_df is not None:
                f_df = past_df.iloc[idx[end_ctx:end_true]][fut_cols].copy()
                f_df[id_col] = vid
                val_fut_parts.append(f_df)
            val_ctx.append(ctx_arr.copy())
            val_true.append(true_arr.copy())
            sel_ids.append(vid)
            if len(sel_ids) >= 64:
                break
        if len(sel_ids) >= 64:
            break

    if not sel_ids:
        return {"suite": "fev-bench", "H_val": 0, "n_val": 0, "n_items_orig": 0, "freq": str(w_freq or ""), "period": int(freq_to_period(w_freq)), "ctx": [], "y_true": []}

    return {
        "suite": "fev-bench",
        "H_val": int(H_val),
        "n_val": len(val_ctx),
        "n_items_orig": int(n_cand),
        "freq": str(w_freq or ""),
        "period": int(freq_to_period(w_freq)),
        "ctx": val_ctx,
        "y_true": val_true,
        "val_past_df": pd.concat(val_past_parts, ignore_index=True),
        "val_future_df": pd.concat(val_fut_parts, ignore_index=True) if val_fut_parts else None,
        "target_columns": list(target_columns),
        "id_col": id_col,
        "ts_col": ts_col,
        "num_variates": int(num_variates),
        "eff_bs": int(eff_bs),
        "quantile_levels": list(quantile_levels),
        "sel_ids": sel_ids,
        "has_known_cov": bool(len(task.known_dynamic_columns) > 0),
    }


def main():
    import fev
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--aion106-zip", type=str, default="/scratch/AION-Phase-106-Independent.zip")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"=== Phase 116 FEV-100 Shard {args.shard_idx}/{args.num_shards} ===", flush=True)
    fb_stats = defaultdict(int)
    bm = fev.Benchmark.from_yaml(str(FEV_TASKS_YAML))
    all_tasks = sorted(bm.tasks, key=lambda t: t.task_name)
    assert len(all_tasks) == 100, f"Expected 100 fev-bench tasks, got {len(all_tasks)}"
    tasks_shard = all_tasks[args.shard_idx :: args.num_shards]
    n_tasks = len(tasks_shard)

    protocol = json.loads(PROTOCOL_FILE.read_text())
    sp = protocol["fev-bench"]
    cache_root = Path(f"/scratch/p116_fev100_cache_s{args.shard_idx}")
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(f"/scratch/p116_fev100_shard{args.shard_idx}.json")

    val_mase_table = defaultdict(dict)
    val_n_table = {}

    # 1) Chronos-3 all 5 sizes (large gets raw+P1g; sub-sizes get raw only)
    for sz in SIZES_ALL:
        ckpt_dir = resolve_ckpt_dir(sz)
        init_spec = {
            "size": sz, "parameter_cap": PARAM_CAPS[sz], "parent_revision": ckpt_dir.name,
            "chronos_forecasting_version": "3.0.0", "inference_dtype": sp["inference_dtype"],
            "batch_size": int(sp["batch_size"]), "context_length": sp["context_length"],
            "cross_learning": bool(sp["cross_learning"]), "known_future_covariates": True,
            "minimum_task_count": 295,
        }
        runner = Chronos3Fev10BRunner(init_spec, ckpt_dir, None, "cuda")
        extract_inputs = (sz == "large")
        print(f"\n--- C3_{sz} (FEV shard {args.shard_idx}, N={n_tasks}) ---", flush=True)
        for idx_t, task in enumerate(tasks_shard, 1):
            key = task.task_name
            sdir = task_slug(cache_root, key)
            sdir.mkdir(parents=True, exist_ok=True)
            task.load_full_dataset(num_proc=1)
            num_variates = len(task.target_columns) + len(task.past_dynamic_columns) + len(task.known_dynamic_columns)
            eff_bs = max(int(runner.batch_size), num_variates)
            task_freq = getattr(task, "freq", None)

            win_q = {"raw": [], "p1g": []}
            fev_inputs, fev_eval_meta = [], []
            val_fold = None
            val_preds = None

            for w_idx, window in enumerate(task.iter_windows(num_proc=1)):
                past_df, future_df, target_columns = runner.pipeline._fev_window_to_df(window, as_univariate=False)
                id_col, ts_col = window.id_column, window.timestamp_column
                H = int(window.horizon)
                w_freq = getattr(window, "freq", None) or task_freq

                df0, q0, q1g, df_idx_groups = runner.predict_fev_df_with_p1g(
                    past_df, future_df, target_columns, H, task.quantile_levels,
                    eff_bs, num_variates, id_col, ts_col, w_freq,
                )
                win_q["raw"].append(q0.astype(np.float32))
                win_q["p1g"].append(q1g.astype(np.float32))

                if w_idx == 0:
                    if extract_inputs:
                        val_fold = build_multi_cut_val_fold(
                            past_df, future_df, target_columns, id_col, ts_col, H,
                            num_variates, eff_bs, task.quantile_levels, w_freq, task,
                        )
                    else:
                        val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))
                    if val_fold and val_fold["ctx"]:
                        _dfv, q0v, q1gv, dvg = runner.predict_fev_df_with_p1g(
                            val_fold["val_past_df"], val_fold["val_future_df"], val_fold["target_columns"],
                            val_fold["H_val"], val_fold["quantile_levels"], val_fold["eff_bs"],
                            val_fold["num_variates"], val_fold["id_col"], val_fold["ts_col"], val_fold["freq"],
                        )
                        val_preds = {
                            "base": [np.stack([q0v[dvg[(iid, col)]] for col in val_fold["target_columns"]], axis=0).astype(np.float32) for iid in val_fold["sel_ids"]],
                            "p1g": [np.stack([q1gv[dvg[(iid, col)]] for col in val_fold["target_columns"]], axis=0).astype(np.float32) for iid in val_fold["sel_ids"]],
                        }
                        if extract_inputs:
                            val_fold["fb_anchor"] = val_preds["base"]

                if extract_inputs:
                    item_groups = past_df.groupby(id_col, sort=False).indices
                    item_ids_order = list(item_groups.keys())
                    col_raw = {col: past_df[col].to_numpy(dtype=np.float32) for col in target_columns}
                    arr2d_items = [np.stack([col_raw[col][item_groups[iid]][-MAX_INPUT_LEN:] for col in target_columns], axis=0) for iid in item_ids_order]
                    q_cols = [str(lvl) for lvl in task.quantile_levels]
                    fev_inputs.append({
                        "H": H, "arr2d_items": arr2d_items, "item_ids_order": item_ids_order,
                        "target_columns": list(target_columns),
                        "df_idx_groups": {k: np.asarray(v, dtype=np.int32) for k, v in df_idx_groups.items()},
                    })
                    fev_eval_meta.append({
                        "df_template": df0[[id_col, ts_col, "target_name"]].copy(),
                        "horizon": int(window.horizon), "target_columns": list(window.target_columns),
                        "q_cols": q_cols, "mid_idx": task.quantile_levels.index(0.5),
                        "quantile_levels": list(task.quantile_levels),
                    })

            pickle.dump(win_q, (sdir / f"c3_{sz}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
            if extract_inputs:
                val_n_table[key] = int(val_fold["n_val"])
                if val_n_table[key] == 0:
                    val_fold["fb_anchor"] = []
                pickle.dump(fev_inputs, (sdir / "fev_inputs.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(fev_eval_meta, (sdir / "fev_eval_meta.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(val_fold, (sdir / "val_fold.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)

            period = int(val_fold["period"])
            if int(val_fold["n_val"]) > 0 and val_preds is not None:
                pickle.dump({f"C3_{sz}": val_preds["base"], f"C3_{sz}_P1g": val_preds["p1g"]}, (sdir / f"val_c3_{sz}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                val_mase_table[key][f"C3_{sz}"] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], val_preds["base"], period)
                val_mase_table[key][f"C3_{sz}_P1g"] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], val_preds["p1g"], period)
            else:
                val_mase_table[key][f"C3_{sz}"] = None
                val_mase_table[key][f"C3_{sz}_P1g"] = None
            print(f"  [C3_{sz} {idx_t:2d}/{n_tasks}] {key:<28} n_val={val_n_table[key]:3d} c3={val_mase_table[key][f'C3_{sz}']}", flush=True)

        del runner
        gc.collect()
        torch.cuda.empty_cache()

    def _run_array_pass(mkey, mtag, pred_fn, sub_tasks=None):
        t_list = sub_tasks or tasks_shard
        for idx_t, task in enumerate(t_list, 1):
            key = task.task_name
            sdir = task_slug(cache_root, key)
            c3_l = pickle.load((sdir / "c3_large.pkl").open("rb"))
            fev_inputs = pickle.load((sdir / "fev_inputs.pkl").open("rb"))
            val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))
            period = int(val_fold["period"])
            out_w = []
            for w_idx, w_in in enumerate(fev_inputs):
                q0_w = c3_l["raw"][w_idx]
                item_ids, tcols, grp = w_in["item_ids_order"], w_in["target_columns"], w_in["df_idx_groups"]
                fb_items = [np.stack([q0_w[grp[(iid, col)]] for col in tcols], axis=0) for iid in item_ids]
                preds = pred_fn(w_in["arr2d_items"], int(w_in["H"]), fb_items, period)
                qw = np.empty_like(q0_w)
                for i_idx, iid in enumerate(item_ids):
                    for c_idx, col in enumerate(tcols):
                        qw[grp[(iid, col)]] = preds[i_idx][c_idx]
                out_w.append(qw.astype(np.float32))
            pickle.dump(out_w, (sdir / f"{mkey}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
            if int(val_fold["n_val"]) > 0 and val_fold["fb_anchor"]:
                qv = pred_fn(val_fold["ctx"], int(val_fold["H_val"]), val_fold["fb_anchor"], period)
                pickle.dump(qv, (sdir / f"val_{mkey}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                val_mase_table[key][mtag] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], qv, period)
            else:
                val_mase_table[key][mtag] = None
            print(f"  [{mtag} {idx_t:2d}/{len(t_list)}] {key:<28} val={val_mase_table[key][mtag]}", flush=True)

    # 2) STAT + C2_raw + T0 + FS + FM25 + TT2 (clean covariate-safe core)
    stat_fns = make_stat_fns(fb_stats)
    _run_array_pass("stat_rf", "STAT_ridge_fourier", stat_fns["STAT_ridge_fourier"])
    _run_array_pass("stat_th", "STAT_damped_theta", stat_fns["STAT_damped_theta"])

    a106_mod, a106_fn = build_aion106_predictor(args.aion106_zip, device="cuda", fb_stats=fb_stats, batch_size=64, apply_postproc=True)
    _run_array_pass("aion106", "AION106", a106_fn)
    del a106_mod; gc.collect(); torch.cuda.empty_cache()

    c2_pipe, c2_arr_fn = build_c2_array_predictor(fb_stats)
    _run_array_pass("c2_raw", "C2_raw", c2_arr_fn)
    del c2_pipe; gc.collect(); torch.cuda.empty_cache()

    t0_mod, t0_ns_fn, t0_sym_fn = build_t0_predictors(fb_stats)
    _run_array_pass("t0_nosym", "T0_gamma_nosym", t0_ns_fn)
    td_tasks = [t for t in tasks_shard if safe_needs_differencing(getattr(t, "freq", None))]
    for t in tasks_shard:
        if t not in td_tasks:
            val_mase_table[t.task_name]["T0_gamma_sym"] = None
    if td_tasks:
        _run_array_pass("t0_sym", "T0_gamma_sym", t0_sym_fn, td_tasks)
    del t0_mod; gc.collect(); torch.cuda.empty_cache()

    fs_mod, fs_fn = build_fs_predictor(fb_stats)
    _run_array_pass("fs", "FS_flowstate_18M", fs_fn)
    del fs_mod; gc.collect(); torch.cuda.empty_cache()

    fm_mod, fm_fn = build_fm25_predictor(fb_stats)
    _run_array_pass("fm25", "FM25_timesfm25", fm_fn)
    del fm_mod; gc.collect(); torch.cuda.empty_cache()

    tt_mod, tt_fn = build_toto2_predictor(fb_stats)
    _run_array_pass("tt", "TT_toto2_2p5B", tt_fn)
    del tt_mod; gc.collect(); torch.cuda.empty_cache()

    # 3) Score shard tasks across 5 sizes: C3, Lite_p9, S7_nocov, S7_v2
    stat_set = {"STAT_ridge_fourier", "STAT_damped_theta"}
    cov_blind_set = {"C2_raw", "FM25_timesfm25", "FS_flowstate_18M", "TT_toto2_2p5B", "STAT_ridge_fourier", "STAT_damped_theta", "T0_gamma_nosym", "T0_gamma_sym", "AION106"}
    results = {"suite": "fev-bench", "shard_idx": args.shard_idx, "num_shards": args.num_shards, "tasks": {}, "fallback_stats": dict(fb_stats)}

    for idx_t, fev_task in enumerate(tasks_shard, 1):
        key = fev_task.task_name
        sdir = task_slug(cache_root, key)
        fev_task.load_full_dataset(num_proc=1)

        c3_by_sz = {sz: pickle.load((sdir / f"c3_{sz}.pkl").open("rb")) for sz in SIZES_ALL}
        c2_q = pickle.load((sdir / "c2_raw.pkl").open("rb"))
        a106_q = pickle.load((sdir / "aion106.pkl").open("rb"))
        rf_q = pickle.load((sdir / "stat_rf.pkl").open("rb"))
        th_q = pickle.load((sdir / "stat_th.pkl").open("rb"))
        t0_ns_q = pickle.load((sdir / "t0_nosym.pkl").open("rb"))
        fs_q = pickle.load((sdir / "fs.pkl").open("rb"))
        fm25_q = pickle.load((sdir / "fm25.pkl").open("rb"))
        tt_q = pickle.load((sdir / "tt.pkl").open("rb"))
        fev_inputs = pickle.load((sdir / "fev_inputs.pkl").open("rb"))
        fev_eval_meta = pickle.load((sdir / "fev_eval_meta.pkl").open("rb"))
        val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))

        period = int(val_fold["period"])
        td = safe_needs_differencing(val_fold["freq"])
        is_subd = is_subdaily_freq(val_fold["freq"])
        n_val = int(val_fold["n_val"])
        has_known_cov = bool(val_fold.get("has_known_cov", False))
        verrs = dict(val_mase_table[key])
        H_test = int(fev_inputs[0]["H"])
        h_indices = build_fev_h_indices(fev_inputs)
        t0_sym_q = pickle.load((sdir / "t0_sym.pkl").open("rb")) if (td and (sdir / "t0_sym.pkl").exists()) else t0_ns_q

        if n_val > 0:
            vc3_by_sz = {sz: pickle.load((sdir / f"val_c3_{sz}.pkl").open("rb")) for sz in SIZES_ALL}
            vc2_q = pickle.load((sdir / "val_c2_raw.pkl").open("rb"))
            va106_q = pickle.load((sdir / "val_aion106.pkl").open("rb"))
            vrf_q = pickle.load((sdir / "val_stat_rf.pkl").open("rb"))
            vth_q = pickle.load((sdir / "val_stat_th.pkl").open("rb"))
            vt0_ns_q = pickle.load((sdir / "val_t0_nosym.pkl").open("rb"))
            vfs_q = pickle.load((sdir / "val_fs.pkl").open("rb"))
            vfm25_q = pickle.load((sdir / "val_fm25.pkl").open("rb"))
            vtt_q = pickle.load((sdir / "val_tt.pkl").open("rb"))
            vt0_sym_q = pickle.load((sdir / "val_t0_sym.pkl").open("rb")) if (td and (sdir / "val_t0_sym.pkl").exists()) else vt0_ns_q
        else:
            vc3_by_sz = {sz: {f"C3_{sz}": [], f"C3_{sz}_P1g": []} for sz in SIZES_ALL}
            vc2_q, va106_q, vrf_q, vth_q, vt0_ns_q, vt0_sym_q, vfs_q, vfm25_q, vtt_q = [[] for _ in range(9)]

        v_windows = {}
        diag_info = {}
        for sz in SIZES_ALL:
            sz_q, vsz_q = c3_by_sz[sz], vc3_by_sz[sz]
            ref_name = f"C3_{sz}"
            v_windows[ref_name] = sz_q["raw"]

            if sz == "large":
                base_names = [ref_name, f"C3_{sz}_P1g"]
                base_lists = [sz_q["raw"], sz_q["p1g"]]
                base_vlists = [vsz_q[ref_name], vsz_q[f"C3_{sz}_P1g"]]
                c3_fam_old = [ref_name, f"C3_{sz}_P1g"]
                lb_w = np.array([[0.5, 0.5]], dtype=np.float64)
                lb_5050_q = pool_fev_windows_hweights([c3_by_sz["large"]["raw"], c3_by_sz["base"]["raw"]], lb_w, [np.zeros_like(hi) for hi in h_indices])
                if n_val > 0:
                    vlb = pool_task_list([vc3_by_sz["large"]["C3_large"], vc3_by_sz["base"]["C3_base"]], [0.5, 0.5])
                    verrs["C3_lb_5050"] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], vlb, period)
                else:
                    vlb = []
                    verrs["C3_lb_5050"] = None
                base_names.extend(["C3_base", "C3_small", "C3_lb_5050"])
                base_lists.extend([c3_by_sz["base"]["raw"], c3_by_sz["small"]["raw"], lb_5050_q])
                base_vlists.extend([vc3_by_sz["base"]["C3_base"], vc3_by_sz["small"]["C3_small"], vlb])
                c3_fam_old.extend(["C3_base", "C3_small", "C3_lb_5050"])
                sub_gates_v1 = {"C3_base": 0.96, "C3_small": 0.96, "C3_lb_5050": 0.985}
                sub_gates_v2 = {"C3_base": 0.94, "C3_small": 0.92, "C3_lb_5050": 0.97}
                cov_aware = {ref_name, f"C3_{sz}_P1g"}
                strict_views = {f"C3_{sz}_P1g"}
            else:
                base_names = [ref_name]
                base_lists = [sz_q["raw"]]
                base_vlists = [vsz_q[ref_name]]
                c3_fam_old = [ref_name]
                sub_gates_v1 = None
                sub_gates_v2 = None
                cov_aware = {ref_name}
                strict_views = set()

            lite_aux_n = ["C2_raw", "T0_gamma_nosym", "FS_flowstate_18M", "FM25_timesfm25", "STAT_ridge_fourier", "STAT_damped_theta"]
            lite_aux_l = [c2_q, t0_ns_q, fs_q, fm25_q, rf_q, th_q]
            lite_aux_vl = [vc2_q, vt0_ns_q, vfs_q, vfm25_q, vrf_q, vth_q]
            if td:
                lite_aux_n.append("T0_gamma_sym"); lite_aux_l.append(t0_sym_q); lite_aux_vl.append(vt0_sym_q)

            # 1) Lite_p9
            ln, ll, lvl = base_names + lite_aux_n, base_lists + lite_aux_l, base_vlists + lite_aux_vl
            fams_lite = {
                "C3": c3_fam_old, "C2": ["C2_raw"], "T0": ["T0_gamma_nosym", "T0_gamma_sym"] if td else ["T0_gamma_nosym"],
                "FS": ["FS_flowstate_18M"], "FM25": ["FM25_timesfm25"], "STAT": ["STAT_ridge_fourier", "STAT_damped_theta"],
            }
            w_r3 = compute_family_router_v3(verrs, ln, fams_lite, n_val, beta=20.0, guard_mult=1.06, gates=sub_gates_v1, ref_key=ref_name)
            _, w_hk_p9, _ = fit_logmase_horizon_binned(
                val_fold, verrs, lvl, ln, w_r3, H_test,
                gates=sub_gates_v1, ref_key=ref_name, stat_names=stat_set, stat_max_mult=1.12,
            )
            v_windows[f"AION_{sz}_Lite_p9"] = pool_fev_windows_hweights(ll, w_hk_p9, h_indices)

            # 2) S7_nocov & S7_v2 (+ TT_toto2_2p5B, strict covariate protection + DOF gating)
            s7_n = ln + ["TT_toto2_2p5B"]
            s7_l = ll + [tt_q]
            s7_vl = lvl + [vtt_q]
            fams_s7 = {**fams_lite, "Toto2": ["TT_toto2_2p5B"]}

            wg_n, whk_n, _, info_n = fit_s7_eb(
                val_fold, verrs, s7_vl, s7_n, fams_s7, H_test,
                ref_key=ref_name, sub_gates=sub_gates_v1, stat_names=stat_set, stat_max_mult=0.90,
                strict_view_names=strict_views, has_known_cov=has_known_cov,
                cov_blind_names=cov_blind_set, cov_aware_names=cov_aware,
            )
            p_nocov = pool_fev_windows_hweights(s7_l, whk_n, h_indices)
            v_windows[f"AION_{sz}_S7_nocov"] = p_nocov
            v_windows[f"AION_{sz}_S7_subdaily"] = p_nocov if is_subd else sz_q["raw"]

            wg_v2, whk_v2, _, info_v2 = fit_s7_eb_v2(
                val_fold, verrs, s7_vl, s7_n, fams_s7, H_test,
                ref_key=ref_name, sub_gates=sub_gates_v2, stat_names=stat_set, stat_max_mult=0.90,
                strict_view_names=strict_views, has_known_cov=has_known_cov,
                cov_blind_names=cov_blind_set, cov_aware_names=cov_aware,
                min_n_eff=6, t_ens_min=1.5, eb_scale=0.75, sub_t_min=2.0, use_n_items_orig=True,
            )
            p_v2 = pool_fev_windows_hweights(s7_l, whk_v2, h_indices)
            v_windows[f"AION_{sz}_S7_v2"] = p_v2
            v_windows[f"AION_{sz}_S7_subdaily_v2"] = p_v2 if is_subd else sz_q["raw"]

            # Phase 116: Drop C3_base/C3_small/C3_lb_5050 from large (eliminates M_DENSE_1H -14.84% blow-up!)
            drop_sub = {"C3_base", "C3_small", "C3_lb_5050"} if sz == "large" else set()
            ns_idx = [i for i, n in enumerate(s7_n) if n not in drop_sub]
            ns_n = [s7_n[i] for i in ns_idx]; ns_l = [s7_l[i] for i in ns_idx]; ns_vl = [s7_vl[i] for i in ns_idx]
            fams_ns = {fk: [x for x in fv if x not in drop_sub] for fk, fv in fams_s7.items()}
            fams_ns = {fk: fv for fk, fv in fams_ns.items() if fv}

            wg_ns1, whk_ns1, _, info_ns1 = fit_s7_eb(
                val_fold, verrs, ns_vl, ns_n, fams_ns, H_test,
                ref_key=ref_name, sub_gates=None, stat_names=stat_set, stat_max_mult=0.90,
                strict_view_names=strict_views, has_known_cov=has_known_cov,
                cov_blind_names=cov_blind_set, cov_aware_names=cov_aware,
            )
            p_ns1 = pool_fev_windows_hweights(ns_l, whk_ns1, h_indices)
            v_windows[f"AION_{sz}_S7_subdaily_nosub"] = p_ns1 if is_subd else sz_q["raw"]

            wg_ns2, whk_ns2, _, info_ns2 = fit_s7_eb_v2(
                val_fold, verrs, ns_vl, ns_n, fams_ns, H_test,
                ref_key=ref_name, sub_gates=None, stat_names=stat_set, stat_max_mult=0.90,
                strict_view_names=strict_views, has_known_cov=has_known_cov,
                cov_blind_names=cov_blind_set, cov_aware_names=cov_aware,
                min_n_eff=6, t_ens_min=1.5, eb_scale=0.75, sub_t_min=2.0, use_n_items_orig=True,
            )
            p_ns2 = pool_fev_windows_hweights(ns_l, whk_ns2, h_indices)
            v_windows[f"AION_{sz}_S7_subdaily_v2_nosub"] = p_ns2 if is_subd else sz_q["raw"]

            wg_eb, whk_eb, _, info_eb = fit_s7_eb_v2(
                val_fold, verrs, ns_vl, ns_n, fams_ns, H_test,
                ref_key=ref_name, sub_gates=None, stat_names=stat_set, stat_max_mult=0.90,
                strict_view_names=strict_views, has_known_cov=has_known_cov,
                cov_blind_names=cov_blind_set, cov_aware_names=cov_aware,
                min_n_eff=6, t_ens_min=1.0, eb_scale=0.55, sub_t_min=1.5, use_n_items_orig=True,
            )
            p_eb = pool_fev_windows_hweights(ns_l, whk_eb, h_indices)
            v_windows[f"AION_{sz}_S7_all_nosub_eb10"] = p_eb
            v_windows[f"AION_{sz}_S7_subdaily_nosub_eb10"] = p_eb if is_subd else sz_q["raw"]

            if is_subd:
                an = ns_n + ["AION106"]; al = ns_l + [a106_q]; avl = ns_vl + [va106_q]
                afams = {**fams_ns, "AION106": ["AION106"]}
                wg_a, whk_a, _, info_a = fit_s7_eb_v2(
                    val_fold, verrs, avl, an, afams, H_test,
                    ref_key=ref_name, sub_gates=None, stat_names=stat_set, stat_max_mult=0.90,
                    strict_view_names=strict_views, has_known_cov=has_known_cov,
                    cov_blind_names=cov_blind_set, cov_aware_names=cov_aware,
                    min_n_eff=6, t_ens_min=1.5, eb_scale=0.75, sub_t_min=2.0, use_n_items_orig=True,
                )
                v_windows[f"AION_{sz}_S7_subdaily_v2_nosub_a106"] = pool_fev_windows_hweights(al, whk_a, h_indices)
            else:
                v_windows[f"AION_{sz}_S7_subdaily_v2_nosub_a106"] = sz_q["raw"]
                info_a = {"note": "daily+_c3_raw"}

            diag_info[sz] = {"is_subdaily": bool(is_subd), "s7_nocov": info_n, "s7_v2": info_v2,
                             "ns1": info_ns1, "ns2": info_ns2, "eb10": info_eb, "a106": info_a,
                             "top_w_ns2": {ns_n[i]: round(w, 3) for i, w in enumerate(wg_ns2) if w > 0.02}}

        metrics_by_v = {}
        for v_name, arr_w in v_windows.items():
            df_preds = []
            for w_meta, q_arr in zip(fev_eval_meta, arr_w, strict=True):
                df_v = w_meta["df_template"].copy()
                for j, qc in enumerate(w_meta["q_cols"]):
                    df_v[qc] = q_arr[:, j]
                df_v["predictions"] = q_arr[:, w_meta["mid_idx"]]
                df_preds.append(
                    fev.utils.convert_forecast_df_to_predictions(
                        df_v, horizon=w_meta["horizon"], quantile_levels=w_meta["quantile_levels"], target_columns=w_meta["target_columns"],
                    )
                )
            sz_lbl = v_name.split("_")[1] if v_name.startswith(("C3_", "AION_")) else "large"
            metrics_by_v[v_name] = fev_metrics(fev_task, df_preds, sz_lbl)

        results["tasks"][key] = {
            "metrics": metrics_by_v, "n_val": int(n_val), "n_items_orig": int(val_fold.get("n_items_orig", n_val)),
            "freq": str(val_fold["freq"]), "is_subdaily": bool(is_subd), "td": bool(td), "has_known_cov": has_known_cov, "diag": diag_info,
        }
        results["fallback_stats"] = dict(fb_stats)
        out_path.write_text(json.dumps(results, indent=2, default=str) + "\n")
        shutil.rmtree(sdir, ignore_errors=True)
        gc.collect()

        c3l = metrics_by_v["C3_large"]["MASE"]
        print(
            f"  SCORED [{idx_t:2d}/{n_tasks}] {key:<28} | Lite={100*(1-metrics_by_v['AION_large_Lite_p9']['MASE']/c3l):+6.2f}% "
            f"| S7noc={100*(1-metrics_by_v['AION_large_S7_nocov']['MASE']/c3l):+6.2f}% "
            f"| S7_v2={100*(1-metrics_by_v['AION_large_S7_v2']['MASE']/c3l):+6.2f}%",
            flush=True,
        )

    print(f"\nP116_FEV100_SHARD{args.shard_idx}_DONE ({time.perf_counter() - t_start:.1f}s) | fb={dict(fb_stats)}", flush=True)


if __name__ == "__main__":
    main()
