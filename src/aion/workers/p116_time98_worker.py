#!/usr/bin/env python3
"""Phase 10B Sharded Worker: TIME (98 tasks x 5 sizes) comparing S6_p9, S6_plus (+PTFM_r1/TX2_zs/C2), and S7_soft."""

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
    build_aion106_predictor,
    apply_online_residual_correction,
    fit_s7_online_rolling,
    is_subdaily_freq,
    DECILES,
    PARAM_CAPS,
    PROTOCOL_FILE,
    SIZES_ALL,
    TASKS_FILE,
    build_ptfm_r1_predictor,
    build_tirex2_predictor,
    check_safe_log_transform,
    check_seasonal_unweighted,
    compute_family_router_v3,
    compute_val_mase,
    enforce_monotonic,
    fit_logmase_horizon_binned,
    fit_s7_eb_v2,
    freq_rule,
    freq_to_period,
    pool_task_list,
    pool_task_list_hweights,
    resolve_ckpt_dir,
    safe_needs_differencing,
    task_slug,
    unwrap_target,
    rewrap_target,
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
from score_task import time_score


def make_cutoff_key(start, L: int, off) -> str:
    try:
        c = start + L
    except Exception:
        c = pd.Timestamp(start) + (L * off if off is not None else L)
    return str(c)


def build_time_val_fold(dataset) -> dict:
    freq = str(getattr(dataset, "freq", ""))
    H_test = int(dataset.prediction_length)
    off = pd.tseries.frequencies.to_offset(freq) if freq else None
    # GluonTS iterates in series-major order. Only the first input per series
    # precedes every test target. Keep all origins for inference and scoring.
    windows = int(dataset.windows)
    if windows < 1:
        raise ValueError("No test window")
    items, test_cutoffs, raw_test_items = [], [], []
    for i, row in enumerate(dataset.test_data.input):
        arr = np.atleast_2d(np.array(row["target"], dtype=np.float32, copy=True))
        length = arr.shape[-1]
        ck = make_cutoff_key(row["start"], length, off)
        raw_test_items.append(arr)
        test_cutoffs.append(ck)
        j = i % windows
        if j == 0:
            first_length = length
            first_id, first_start = row.get("item_id"), row["start"]
            if length >= 24 and np.isfinite(arr).any(axis=-1).all():
                items.append((arr, ck, first_start))
        elif (length != first_length + j * H_test or row["start"] != first_start
              or row.get("item_id") != first_id):
            raise ValueError(f"Unexpected TIME rolling order at row {i}")
    if not raw_test_items or len(raw_test_items) % windows:
        raise ValueError("Incomplete TIME rolling series")
    if not items:
        return {"H_val": 0, "n_val": 0, "freq": freq, "period": freq_to_period(freq), "ctx": [], "y_true": [], "val_cutoffs": [], "test_cutoffs": test_cutoffs, "raw_test_items": raw_test_items}

    min_L = min(a.shape[-1] for a, _, _ in items)
    H_val = H_test if min_L >= 2 * H_test + 16 else max(1, min(H_test, min_L // 3))
    eligible = [(a, ck, st) for a, ck, st in items if a.shape[-1] >= H_val + 16 and np.isfinite(a[:, :-H_val]).any(axis=-1).all()]
    if not eligible:
        return {"H_val": 0, "n_val": 0, "freq": freq, "period": freq_to_period(freq), "ctx": [], "y_true": [], "val_cutoffs": [], "test_cutoffs": test_cutoffs, "raw_test_items": raw_test_items}

    val_ctx, val_true, val_cutoffs = [], [], []
    if len(eligible) < 32:
        for a, _ck, st in eligible:
            L = a.shape[-1]
            for offset in (1, 2, 3, 4, 5):
                if L >= (offset + 1) * H_val + 16:
                    end_ctx = L - offset * H_val
                    end_true = L - (offset - 1) * H_val if offset > 1 else L
                    ctx_o = a[:, :end_ctx]
                    if np.isfinite(ctx_o).any(axis=-1).all():
                        val_ctx.append(ctx_o.copy())
                        val_true.append(a[:, end_ctx:end_true].copy())
                        val_cutoffs.append(make_cutoff_key(st, end_ctx, off))
    else:
        if len(eligible) > 256:
            idx = np.linspace(0, len(eligible) - 1, 256, dtype=int)
            eligible = [eligible[int(j)] for j in idx]
        for a, _ck, st in eligible:
            end_ctx = a.shape[-1] - H_val
            val_ctx.append(a[:, :end_ctx].copy())
            val_true.append(a[:, end_ctx:].copy())
            val_cutoffs.append(make_cutoff_key(st, end_ctx, off))

    return {
        "H_val": int(H_val), "n_val": len(val_ctx), "freq": freq, "period": freq_to_period(freq),
        "ctx": val_ctx, "y_true": val_true, "val_cutoffs": val_cutoffs,
        "test_cutoffs": test_cutoffs, "raw_test_items": raw_test_items,
    }


class Chronos3Time10BRunner(PublisherPredictor):
    def __init__(self, spec, parent, adapter, device):
        super().__init__(spec, parent, adapter, device)
        self.size = getattr(self, "size", spec["size"])
        self.recording = False
        self.call_batches = {"raw": [], "p1g": []}
        self.raw_calls = []

    def reset_recording(self, record_inputs: bool):
        self.recording = record_inputs
        self.call_batches = {"raw": [], "p1g": []}
        self.raw_calls = []

    def _predict_quantiles_oom(self, inputs, prediction_length, batch_size, *, cross_learning, context_length, trend_differencing, clip_nonnegative=True, snap_integers=True) -> list[np.ndarray]:
        cur_bs = max(1, int(batch_size))
        while True:
            try:
                quantiles, _ = self.pipeline.predict_quantiles(
                    inputs=inputs, prediction_length=prediction_length, quantile_levels=DECILES,
                    batch_size=cur_bs, context_length=context_length, cross_learning=cross_learning,
                    trend_differencing=trend_differencing, clip_nonnegative=clip_nonnegative, snap_integers=snap_integers,
                )
                return [q.float().cpu().numpy() for q in quantiles]
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise

    def predict_arrays_raw_p1g(self, histories, H: int, freq: str, batch_size: int, x0_list=None):
        rule = freq_rule(freq)
        td = safe_needs_differencing(freq)
        period = freq_to_period(freq)
        if x0_list is None:
            x0_list = self._predict_quantiles_oom(histories, H, batch_size, cross_learning=False, context_length=self.context_length, trend_differencing=td)

        log_inputs, log_meta = [], {}
        seas_inputs, seas_meta = [], {}
        for i, h in enumerate(histories):
            orig = unwrap_target(h).astype(np.float32, copy=True)
            was_1d = orig.ndim == 1
            arr2d = orig[None, :].copy() if was_1d else orig.copy()
            arr_log, arr_seas = arr2d.copy(), arr2d.copy()
            for c in range(arr2d.shape[0]):
                z, lm = check_safe_log_transform(arr_log[c])
                if lm is not None:
                    arr_log[c] = z; log_meta[(i, c)] = lm
                res, sm = check_seasonal_unweighted(arr_seas[c], period, H, rule=rule)
                if sm is not None:
                    arr_seas[c] = res; seas_meta[(i, c)] = sm
            log_inputs.append(rewrap_target(h, arr_log[0] if was_1d else arr_log))
            seas_inputs.append(rewrap_target(h, arr_seas[0] if was_1d else arr_seas))

        q_log_raw = None
        if log_meta:
            q_z = self._predict_quantiles_oom(log_inputs, H, batch_size, cross_learning=False, context_length=self.context_length, trend_differencing=td, clip_nonnegative=False, snap_integers=False)
            q_log_raw = []
            for i, q0 in enumerate(x0_list):
                out = q0.copy()
                for c in range(q0.shape[0]):
                    meta = log_meta.get((i, c))
                    if meta is not None:
                        m, s, z_max, nonneg, is_int = meta
                        qi = m + s * np.expm1(np.clip(q_z[i][c], -2.0, min(z_max + 2.0, 15.0)))
                        if nonneg: qi = np.maximum(qi, 0.0)
                        if is_int: qi = np.round(qi)
                        out[c] = qi
                q_log_raw.append(out)

        q_seas_raw = None
        if seas_meta:
            q_res = self._predict_quantiles_oom(seas_inputs, H, batch_size, cross_learning=False, context_length=self.context_length, trend_differencing=td, clip_nonnegative=False, snap_integers=False)
            q_seas_raw = []
            for i, q0 in enumerate(x0_list):
                out = q0.copy()
                for c in range(q0.shape[0]):
                    meta = seas_meta.get((i, c))
                    if meta is not None:
                        s_fut, nonneg, is_int = meta
                        qs = q_res[i][c] + s_fut
                        if nonneg: qs = np.maximum(qs, 0.0)
                        if is_int: qs = np.round(qs)
                        out[c] = qs
                q_seas_raw.append(out)

        x1g_list = []
        for i, q0 in enumerate(x0_list):
            out_g = q0.copy()
            changed = False
            for c in range(q0.shape[0]):
                hl, hs = (i, c) in log_meta, (i, c) in seas_meta
                if hl and hs:
                    out_g[c] = 0.50 * q0[c] + 0.25 * q_log_raw[i][c] + 0.25 * q_seas_raw[i][c]; changed = True
                elif hl:
                    out_g[c] = 0.70 * q0[c] + 0.30 * q_log_raw[i][c]; changed = True
                elif hs:
                    out_g[c] = 0.70 * q0[c] + 0.30 * q_seas_raw[i][c]; changed = True
            x1g_list.append(enforce_monotonic(out_g, "P1g") if changed else q0)
        return x0_list, x1g_list

    def predict_causal_cross_grouped(self, inputs_with_cutoffs, H, freq, fallback_list, batch_size):
        td = safe_needs_differencing(freq)
        groups = defaultdict(list)
        for idx, (arr2d, ckey) in enumerate(inputs_with_cutoffs):
            groups[ckey].append((idx, arr2d))
        out = [None] * len(inputs_with_cutoffs)
        for _ckey, members in groups.items():
            if len(members) == 1:
                out[members[0][0]] = fallback_list[members[0][0]]
                continue
            group_inputs = [{"target": arr[0] if arr.shape[0] == 1 else arr} for _, arr in members]
            preds = self._predict_quantiles_oom(group_inputs, H, batch_size, cross_learning=True, context_length=self.context_length, trend_differencing=td)
            for (orig_idx, _), pred in zip(members, preds, strict=True):
                out[orig_idx] = enforce_monotonic(pred, "ccross")
        return out

    def predict_histories(self, histories, dataset, batch_size, *, cross_learning=None):
        H = int(dataset.prediction_length)
        freq = str(getattr(dataset, "freq", ""))
        cur_bs = int(batch_size)
        while True:
            try:
                x0 = super().predict_histories(histories, dataset, cur_bs, cross_learning=cross_learning)
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise
        _, x1g = self.predict_arrays_raw_p1g(histories, H, freq, cur_bs, x0_list=x0)
        self.call_batches["raw"].append([q.astype(np.float32) for q in x0])
        self.call_batches["p1g"].append([q.astype(np.float32) for q in x1g])
        if self.recording:
            arr2d_all = []
            for h in histories:
                orig = unwrap_target(h).astype(np.float32, copy=True)
                arr2d_all.append(orig[None, :].copy() if orig.ndim == 1 else orig.copy())
            self.raw_calls.append((arr2d_all, H))
        return x0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--aion106-zip", type=str, default="/scratch/AION-Phase-106-Independent.zip")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("VALIDATION first_origin_v1", flush=True)
    print(f"=== Phase 116 TIME-98 Shard {args.shard_idx}/{args.num_shards} ===", flush=True)
    fb_stats = defaultdict(int)
    registry = json.loads(TASKS_FILE.read_text())
    protocol = json.loads(PROTOCOL_FILE.read_text())
    sp = protocol["TIME"]

    all_keys = sorted(registry["TIME"].keys())
    assert len(all_keys) == 98, f"Expected 98 TIME tasks, got {len(all_keys)}"
    tasks_shard = all_keys[args.shard_idx :: args.num_shards]
    n_tasks = len(tasks_shard)

    cache_root = Path(f"/scratch/p116_time98_cache_s{args.shard_idx}")
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(f"/scratch/p116_time98_shard{args.shard_idx}.json")

    val_mase_table = defaultdict(dict)
    val_n_table, window_counts = {}, {}

    # 1) C3 Large (extract raw_calls, cutoffs, val_fold)
    ckpt_l = resolve_ckpt_dir("large")
    runner_l = Chronos3Time10BRunner({
        "size": "large", "parameter_cap": PARAM_CAPS["large"], "parent_revision": ckpt_l.name,
        "chronos_forecasting_version": "3.0.0", "inference_dtype": sp["inference_dtype"],
        "batch_size": int(sp["batch_size"]), "context_length": sp["context_length"],
        "cross_learning": bool(sp["cross_learning"]), "known_future_covariates": True, "minimum_task_count": 295,
    }, ckpt_l, None, "cuda")
    print(f"\n--- C3_large (TIME shard {args.shard_idx}, N={n_tasks}) ---", flush=True)
    for idx_t, key in enumerate(tasks_shard, 1):
        sdir = task_slug(cache_root, key)
        sdir.mkdir(parents=True, exist_ok=True)
        runner_l.reset_recording(record_inputs=True)
        ds_holder = []
        time_score(runner_l, registry["TIME"][key], forecast_dataset=lambda ds: (ds_holder.append(ds) or runner_l.predict_time_dataset(ds)))
        ds_obj = ds_holder[0]
        freq, H_test = str(getattr(ds_obj, "freq", "")), int(ds_obj.prediction_length)
        period = freq_to_period(freq)
        out_l = {k: [q.astype(np.float32) for b in runner_l.call_batches[k] for q in b] for k in runner_l.call_batches}
        pickle.dump({"calls": runner_l.raw_calls, "freq": freq, "period": period, "H": H_test}, (sdir / "raw_calls.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
        window_counts[key] = int(ds_obj.windows)
        val_fold = build_time_val_fold(ds_obj)
        raw_test_items = val_fold.pop("raw_test_items")
        pickle.dump({"cutoffs": val_fold["test_cutoffs"], "items": raw_test_items}, (sdir / "test_cutoffs.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
        out_l["ccross"] = runner_l.predict_causal_cross_grouped(list(zip(raw_test_items, val_fold["test_cutoffs"], strict=True)), H_test, freq, out_l["raw"], runner_l.batch_size)
        pickle.dump(out_l, (sdir / "c3_large.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)

        n_val = int(val_fold["n_val"])
        val_n_table[key] = n_val
        if n_val > 0:
            H_val, val_ctx = int(val_fold["H_val"]), val_fold["ctx"]
            val_hist = [{"target": a[0] if a.shape[0] == 1 else a} for a in val_ctx]
            qv0, qvp = runner_l.predict_arrays_raw_p1g(val_hist, H_val, freq, runner_l.batch_size)
            qvcc = runner_l.predict_causal_cross_grouped(list(zip(val_ctx, val_fold["val_cutoffs"], strict=True)), H_val, freq, qv0, runner_l.batch_size)
            vdict = {"C3_large": qv0, "C3_large_P1g": qvp, "C3_large_ccross": qvcc}
            pickle.dump(vdict, (sdir / "val_c3_large.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
            for tag, qp in vdict.items():
                val_mase_table[key][tag] = compute_val_mase(val_ctx, val_fold["y_true"], qp, period)
            val_fold["fb_anchor"] = qv0
        else:
            val_fold["fb_anchor"] = []
        pickle.dump(val_fold, (sdir / "val_fold.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
        runner_l.reset_recording(record_inputs=False)
        print(f"  [C3_large {idx_t:2d}/{n_tasks}] {key:<32} n_val={n_val:3d} raw={val_mase_table[key].get('C3_large')}", flush=True)
    del runner_l; gc.collect(); torch.cuda.empty_cache()

    # 2) Other 4 Chronos-3 sizes (raw + P1g + ccross)
    for sz in ("base", "small", "mini", "tiny"):
        ckpt = resolve_ckpt_dir(sz)
        runner = Chronos3Time10BRunner({
            "size": sz, "parameter_cap": PARAM_CAPS[sz], "parent_revision": ckpt.name,
            "chronos_forecasting_version": "3.0.0", "inference_dtype": sp["inference_dtype"],
            "batch_size": int(sp["batch_size"]), "context_length": sp["context_length"],
            "cross_learning": bool(sp["cross_learning"]), "known_future_covariates": True, "minimum_task_count": 295,
        }, ckpt, None, "cuda")
        print(f"\n--- C3_{sz} (TIME shard {args.shard_idx}, N={n_tasks}) ---", flush=True)
        for idx_t, key in enumerate(tasks_shard, 1):
            sdir = task_slug(cache_root, key)
            rc = pickle.load((sdir / "raw_calls.pkl").open("rb"))
            tc = pickle.load((sdir / "test_cutoffs.pkl").open("rb"))
            val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))
            calls, period, freq, H_test = rc["calls"], rc["period"], val_fold["freq"], int(rc["H"])
            b_lists = defaultdict(list)
            for arr2d_all, H_c in calls:
                hist_in = [{"target": a[0] if a.shape[0] == 1 else a} for a in arr2d_all]
                q_r, q_p = runner.predict_arrays_raw_p1g(hist_in, H_c, freq, runner.batch_size)
                b_lists["raw"].extend([q.astype(np.float32) for q in q_r])
                b_lists["p1g"].extend([q.astype(np.float32) for q in q_p])
            b_lists["ccross"] = runner.predict_causal_cross_grouped(list(zip(tc["items"], tc["cutoffs"], strict=True)), H_test, freq, b_lists["raw"], runner.batch_size)
            pickle.dump(dict(b_lists), (sdir / f"c3_{sz}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)

            if int(val_fold["n_val"]) > 0:
                H_val, val_ctx = int(val_fold["H_val"]), val_fold["ctx"]
                val_hist = [{"target": a[0] if a.shape[0] == 1 else a} for a in val_ctx]
                qv0, qvp = runner.predict_arrays_raw_p1g(val_hist, H_val, freq, runner.batch_size)
                qvcc = runner.predict_causal_cross_grouped(list(zip(val_ctx, val_fold["val_cutoffs"], strict=True)), H_val, freq, qv0, runner.batch_size)
                vdict = {f"C3_{sz}": qv0, f"C3_{sz}_P1g": qvp, f"C3_{sz}_ccross": qvcc}
                pickle.dump(vdict, (sdir / f"val_c3_{sz}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                for tag, qp in vdict.items():
                    val_mase_table[key][tag] = compute_val_mase(val_ctx, val_fold["y_true"], qp, period)
            print(f"  [C3_{sz} {idx_t:2d}/{n_tasks}] {key:<32} raw={val_mase_table[key].get(f'C3_{sz}')}", flush=True)
        del runner; gc.collect(); torch.cuda.empty_cache()

    def _run_cached(mkey, mtag, pred_fn, sub_keys=None):
        t_keys = sub_keys or tasks_shard
        for idx_t, key in enumerate(t_keys, 1):
            sdir = task_slug(cache_root, key)
            c3_raw = pickle.load((sdir / "c3_large.pkl").open("rb"))["raw"]
            rc = pickle.load((sdir / "raw_calls.pkl").open("rb"))
            val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))
            calls, period = rc["calls"], rc["period"]
            offset, preds_all = 0, []
            for arr2d_all, H in calls:
                n_c = len(arr2d_all)
                preds_all.extend(pred_fn(arr2d_all, H, c3_raw[offset : offset + n_c], period))
                offset += n_c
            pickle.dump(preds_all, (sdir / f"{mkey}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
            if int(val_fold["n_val"]) > 0 and val_fold["fb_anchor"]:
                qv = pred_fn(val_fold["ctx"], int(val_fold["H_val"]), val_fold["fb_anchor"], period)
                pickle.dump(qv, (sdir / f"val_{mkey}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                val_mase_table[key][mtag] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], qv, period)
            else:
                val_mase_table[key][mtag] = None
            print(f"  [{mtag} {idx_t:2d}/{len(t_keys)}] {key:<32} val={val_mase_table[key][mtag]}", flush=True)

    # 3) Downstream models: STAT, PTFM_r1, TX2_zs, C2_raw, T0, FS, FM25, TT2
    stat_fns = make_stat_fns(fb_stats)
    _run_cached("stat_rf", "STAT_ridge_fourier", stat_fns["STAT_ridge_fourier"])
    _run_cached("stat_th", "STAT_damped_theta", stat_fns["STAT_damped_theta"])

    a106_mod, a106_fn = build_aion106_predictor(args.aion106_zip, device="cuda", fb_stats=fb_stats, batch_size=64, apply_postproc=True)
    _run_cached("aion106", "AION106", a106_fn)
    del a106_mod; gc.collect(); torch.cuda.empty_cache()

    pt_mod, pt_fn = build_ptfm_r1_predictor(fb_stats)
    _run_cached("ptfm", "PTFM_r1", pt_fn)
    del pt_mod; gc.collect(); torch.cuda.empty_cache()

    tx_mod, tx_fn = build_tirex2_predictor("NX-AI/TiRex-2-gifteval-zs", fb_stats)
    _run_cached("tx2", "TX2_zs", tx_fn)
    del tx_mod; gc.collect(); torch.cuda.empty_cache()

    c2_mod, c2_fn = build_c2_array_predictor(fb_stats)
    _run_cached("c2_raw", "C2_raw", c2_fn)
    del c2_mod; gc.collect(); torch.cuda.empty_cache()

    t0_mod, t0_ns_fn, t0_sym_fn = build_t0_predictors(fb_stats)
    _run_cached("t0_nosym", "T0_gamma_nosym", t0_ns_fn)
    td_keys = [k for k in tasks_shard if safe_needs_differencing(pickle.load((task_slug(cache_root, k) / "val_fold.pkl").open("rb"))["freq"])]
    for k in tasks_shard:
        if k not in td_keys:
            val_mase_table[k]["T0_gamma_sym"] = None
    if td_keys:
        _run_cached("t0_sym", "T0_gamma_sym", t0_sym_fn, td_keys)
    del t0_mod; gc.collect(); torch.cuda.empty_cache()

    fs_mod, fs_fn = build_fs_predictor(fb_stats)
    _run_cached("fs", "FS_flowstate_18M", fs_fn)
    del fs_mod; gc.collect(); torch.cuda.empty_cache()

    fm_mod, fm_fn = build_fm25_predictor(fb_stats)
    _run_cached("fm25", "FM25_timesfm25", fm_fn)
    del fm_mod; gc.collect(); torch.cuda.empty_cache()

    tt_mod, tt_fn = build_toto2_predictor(fb_stats)
    _run_cached("tt", "TT_toto2_2p5B", tt_fn)
    del tt_mod; gc.collect(); torch.cuda.empty_cache()

    # 4) Score all 5 sizes: C3, S6_p9, S6_plus, S7_soft
    class DummyPred:
        size = "large"
        device = "cuda"
        batch_size = 128
        context_length = None
        cross_learning = False

    dummy = DummyPred()
    stat_set = {"STAT_ridge_fourier", "STAT_damped_theta"}
    results = {"validation": "first_origin_v1", "suite": "TIME", "shard_idx": args.shard_idx, "num_shards": args.num_shards, "tasks": {}, "fallback_stats": dict(fb_stats)}

    for idx_t, key in enumerate(tasks_shard, 1):
        sdir = task_slug(cache_root, key)
        c3_by_sz = {sz: pickle.load((sdir / f"c3_{sz}.pkl").open("rb")) for sz in SIZES_ALL}
        c2_q = pickle.load((sdir / "c2_raw.pkl").open("rb"))
        ptfm_q = pickle.load((sdir / "ptfm.pkl").open("rb"))
        tx2_q = pickle.load((sdir / "tx2.pkl").open("rb"))
        a106_q = pickle.load((sdir / "aion106.pkl").open("rb"))
        rf_q = pickle.load((sdir / "stat_rf.pkl").open("rb"))
        th_q = pickle.load((sdir / "stat_th.pkl").open("rb"))
        t0_ns_q = pickle.load((sdir / "t0_nosym.pkl").open("rb"))
        fs_q = pickle.load((sdir / "fs.pkl").open("rb"))
        fm25_q = pickle.load((sdir / "fm25.pkl").open("rb"))
        tt_q = pickle.load((sdir / "tt.pkl").open("rb"))
        val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))
        tc_obj = pickle.load((sdir / "test_cutoffs.pkl").open("rb"))
        W_t = int(window_counts[key])
        raw_items_t = tc_obj["items"]
        n_series_t = len(raw_items_t) // W_t
        rolling_histories_t = [[raw_items_t[s * W_t + w] for w in range(W_t)] for s in range(n_series_t)]
        orig_lens_t = [[int(rolling_histories_t[s][w].shape[-1]) for w in range(W_t)] for s in range(n_series_t)]

        period = int(val_fold["period"])
        td = safe_needs_differencing(val_fold["freq"])
        n_val = int(val_fold["n_val"])
        verrs = dict(val_mase_table[key])
        H_test = int(c3_by_sz["large"]["raw"][0].shape[1])
        t0_sym_q = pickle.load((sdir / "t0_sym.pkl").open("rb")) if (td and (sdir / "t0_sym.pkl").exists()) else t0_ns_q

        vc3_by_sz = {sz: pickle.load((sdir / f"val_c3_{sz}.pkl").open("rb")) for sz in SIZES_ALL} if n_val > 0 else {}
        vc2_q = pickle.load((sdir / "val_c2_raw.pkl").open("rb")) if n_val > 0 else []
        vptfm_q = pickle.load((sdir / "val_ptfm.pkl").open("rb")) if n_val > 0 else []
        vtx2_q = pickle.load((sdir / "val_tx2.pkl").open("rb")) if n_val > 0 else []
        va106_q = pickle.load((sdir / "val_aion106.pkl").open("rb")) if n_val > 0 else []
        vrf_q = pickle.load((sdir / "val_stat_rf.pkl").open("rb")) if n_val > 0 else []
        vth_q = pickle.load((sdir / "val_stat_th.pkl").open("rb")) if n_val > 0 else []
        vt0_ns_q = pickle.load((sdir / "val_t0_nosym.pkl").open("rb")) if n_val > 0 else []
        vfs_q = pickle.load((sdir / "val_fs.pkl").open("rb")) if n_val > 0 else []
        vfm25_q = pickle.load((sdir / "val_fm25.pkl").open("rb")) if n_val > 0 else []
        vtt_q = pickle.load((sdir / "val_tt.pkl").open("rb")) if n_val > 0 else []
        vt0_sym_q = pickle.load((sdir / "val_t0_sym.pkl").open("rb")) if (n_val > 0 and td and (sdir / "val_t0_sym.pkl").exists()) else vt0_ns_q

        v_arrays = {"PTFM_r1": ptfm_q, "TX2_zs": tx2_q}
        diag_info = {}
        for sz in SIZES_ALL:
            sz_q, vsz_q = c3_by_sz[sz], vc3_by_sz.get(sz, {})
            ref_name = f"C3_{sz}"
            v_arrays[ref_name] = sz_q["raw"]

            p9_c3_n = [ref_name, f"C3_{sz}_P1g", f"C3_{sz}_ccross"]
            p9_c3_l = [sz_q["raw"], sz_q["p1g"], sz_q["ccross"]]
            p9_c3_vl = [vsz_q.get(ref_name, []), vsz_q.get(f"C3_{sz}_P1g", []), vsz_q.get(f"C3_{sz}_ccross", [])]
            c3_fam_p9 = list(p9_c3_n)
            sub_gates = None
            if sz == "large":
                lb_q = pool_task_list([c3_by_sz["large"]["raw"], c3_by_sz["base"]["raw"]], [0.5, 0.5])
                if n_val > 0:
                    vlb_q = pool_task_list([vc3_by_sz["large"]["C3_large"], vc3_by_sz["base"]["C3_base"]], [0.5, 0.5])
                    verrs["C3_lb_5050"] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], vlb_q, period)
                else:
                    vlb_q = []
                    verrs["C3_lb_5050"] = None
                p9_c3_n.extend(["C3_base", "C3_small", "C3_lb_5050"])
                p9_c3_l.extend([c3_by_sz["base"]["raw"], c3_by_sz["small"]["raw"], lb_q])
                p9_c3_vl.extend([vc3_by_sz.get("base", {}).get("C3_base", []), vc3_by_sz.get("small", {}).get("C3_small", []), vlb_q])
                c3_fam_p9.extend(["C3_base", "C3_small", "C3_lb_5050"])
                sub_gates = {"C3_base": 0.96, "C3_small": 0.96, "C3_lb_5050": 0.985}

            aux_n = ["T0_gamma_nosym", "FS_flowstate_18M", "FM25_timesfm25", "TT_toto2_2p5B", "STAT_ridge_fourier", "STAT_damped_theta"]
            aux_l = [t0_ns_q, fs_q, fm25_q, tt_q, rf_q, th_q]
            aux_vl = [vt0_ns_q, vfs_q, vfm25_q, vtt_q, vrf_q, vth_q]
            if td:
                aux_n.append("T0_gamma_sym"); aux_l.append(t0_sym_q); aux_vl.append(vt0_sym_q)

            # 1) S6_p9 (exact Phase 9A-Fix expert set)
            s6_n, s6_l, s6_vl = p9_c3_n + aux_n, p9_c3_l + aux_l, p9_c3_vl + aux_vl
            fams_s6 = {
                "C3": c3_fam_p9, "T0": ["T0_gamma_nosym", "T0_gamma_sym"] if td else ["T0_gamma_nosym"],
                "FS": ["FS_flowstate_18M"], "FM25": ["FM25_timesfm25"], "Toto2": ["TT_toto2_2p5B"],
                "STAT": ["STAT_ridge_fourier", "STAT_damped_theta"],
            }
            wr3 = compute_family_router_v3(verrs, s6_n, fams_s6, n_val, beta=20.0, guard_mult=1.06, gates=sub_gates, ref_key=ref_name)
            _, whk_p9, _ = fit_logmase_horizon_binned(val_fold, verrs, s6_vl, s6_n, wr3, H_test, gates=sub_gates, ref_key=ref_name, stat_names=stat_set, stat_max_mult=1.50)
            v_arrays[f"AION_{sz}_S6_p9"] = pool_task_list_hweights(s6_l, whk_p9)

            # 2) S6_plus (S6 + PTFM_r1 + TX2_zs + C2_raw)
            plus_n = s6_n + ["PTFM_r1", "TX2_zs", "C2_raw"]
            plus_l = s6_l + [ptfm_q, tx2_q, c2_q]
            plus_vl = s6_vl + [vptfm_q, vtx2_q, vc2_q]
            fams_plus = {**fams_s6, "PTFM": ["PTFM_r1"], "TX2": ["TX2_zs"], "C2": ["C2_raw"]}
            wr3_plus = compute_family_router_v3(verrs, plus_n, fams_plus, n_val, beta=20.0, guard_mult=1.06, gates=sub_gates, ref_key=ref_name)
            wg_plus, whk_plus, _ = fit_logmase_horizon_binned(val_fold, verrs, plus_vl, plus_n, wr3_plus, H_test, gates=sub_gates, ref_key=ref_name, stat_names=stat_set, stat_max_mult=1.50)
            v_arrays[f"AION_{sz}_S6_plus"] = pool_task_list_hweights(plus_l, whk_plus)

            # 3) S7_soft (soft EB-gated + PTFM_r1 + TX2_zs + C2_raw)
            wg_soft, whk_soft, _, info_soft = fit_s7_eb_v2(
                val_fold, verrs, plus_vl, plus_n, fams_plus, H_test,
                ref_key=ref_name, sub_gates=sub_gates, stat_names=stat_set, stat_max_mult=1.05,
                min_n_eff=4, t_ens_min=0.35, eb_scale=0.45, sub_t_min=1.5, use_n_items_orig=False,
            )
            v_arrays[f"AION_{sz}_S7_soft"] = pool_task_list_hweights(plus_l, whk_soft)

            fit_kw_t = dict(sub_gates=sub_gates, stat_names=stat_set, stat_max_mult=1.05,
                            min_n_eff=4, t_ens_min=0.35, eb_scale=0.45, sub_t_min=1.5, use_n_items_orig=False)
            p_on, diag_on = fit_s7_online_rolling(
                val_fold, dict(zip(plus_n, plus_vl, strict=True)),
                rolling_histories_t, orig_lens_t, dict(zip(plus_n, plus_l, strict=True)),
                plus_n, fams_plus, H_test, ref_key=ref_name, n_series=n_series_t, n_windows=W_t,
                fit_kwargs=fit_kw_t,
            )
            v_arrays[f"AION_{sz}_S7_online"] = p_on

            # 1) Tight GIFT-style DOF-aware gating + flat guard
            fit_kw_dof = dict(sub_gates=sub_gates, stat_names=stat_set, stat_max_mult=0.95,
                              min_n_eff=6, t_ens_min=1.5, eb_scale=0.75, sub_t_min=2.0, use_n_items_orig=True)
            p_dof, diag_dof = fit_s7_online_rolling(
                val_fold, dict(zip(plus_n, plus_vl, strict=True)),
                rolling_histories_t, orig_lens_t, dict(zip(plus_n, plus_l, strict=True)),
                plus_n, fams_plus, H_test, ref_key=ref_name, n_series=n_series_t, n_windows=W_t,
                fit_kwargs=fit_kw_dof, min_target_std=1e-6,
            )
            v_arrays[f"AION_{sz}_S7_online_dof"] = p_dof

            # 2) Tight DOF-aware + DROP P1g (caused 3 of worst 5 TIME regressions!)
            drop_p1g = {f"C3_{sz}_P1g"}
            np_idx = [i for i, n in enumerate(plus_n) if n not in drop_p1g]
            np_n = [plus_n[i] for i in np_idx]; np_l = [plus_l[i] for i in np_idx]; np_vl = [plus_vl[i] for i in np_idx]
            fams_np = {fk: [x for x in fv if x not in drop_p1g] for fk, fv in fams_plus.items()}
            fams_np = {fk: fv for fk, fv in fams_np.items() if fv}
            p_np, diag_np = fit_s7_online_rolling(
                val_fold, dict(zip(np_n, np_vl, strict=True)),
                rolling_histories_t, orig_lens_t, dict(zip(np_n, np_l, strict=True)),
                np_n, fams_np, H_test, ref_key=ref_name, n_series=n_series_t, n_windows=W_t,
                fit_kwargs=fit_kw_dof, min_target_std=1e-6,
            )
            v_arrays[f"AION_{sz}_S7_online_dof_nop1g"] = p_np

            # 3) Tight DOF + AION106
            a_n = plus_n + ["AION106"]; a_l = plus_l + [a106_q]; a_vl = plus_vl + [va106_q]
            fams_a = {**fams_plus, "AION106": ["AION106"]}
            p_da, diag_da = fit_s7_online_rolling(
                val_fold, dict(zip(a_n, a_vl, strict=True)),
                rolling_histories_t, orig_lens_t, dict(zip(a_n, a_l, strict=True)),
                a_n, fams_a, H_test, ref_key=ref_name, n_series=n_series_t, n_windows=W_t,
                fit_kwargs=fit_kw_dof, min_target_std=1e-6,
            )
            v_arrays[f"AION_{sz}_S7_online_dof_a106"] = p_da

            # 4) Moderate DOF + DROP P1g + DROP C3_base/C3_small + AION106
            drop_both = {f"C3_{sz}_P1g", "C3_base", "C3_small", "C3_lb_5050"} if sz == "large" else {f"C3_{sz}_P1g"}
            nb_idx = [i for i, n in enumerate(a_n) if n not in drop_both]
            nb_n = [a_n[i] for i in nb_idx]; nb_l = [a_l[i] for i in nb_idx]; nb_vl = [a_vl[i] for i in nb_idx]
            fams_nb = {fk: [x for x in fv if x not in drop_both] for fk, fv in fams_a.items()}
            fams_nb = {fk: fv for fk, fv in fams_nb.items() if fv}
            fit_kw_mod = dict(sub_gates=None, stat_names=stat_set, stat_max_mult=0.95,
                              min_n_eff=6, t_ens_min=1.0, eb_scale=0.55, sub_t_min=1.5, use_n_items_orig=True)
            p_mod, diag_mod = fit_s7_online_rolling(
                val_fold, dict(zip(nb_n, nb_vl, strict=True)),
                rolling_histories_t, orig_lens_t, dict(zip(nb_n, nb_l, strict=True)),
                nb_n, fams_nb, H_test, ref_key=ref_name, n_series=n_series_t, n_windows=W_t,
                fit_kwargs=fit_kw_mod, min_target_std=1e-6,
            )
            v_arrays[f"AION_{sz}_S7_online_mod_nop1g_a106"] = p_mod

            diag_info[sz] = {
                "s7_soft": info_soft,
                "on_last_w": diag_on[-1] if diag_on else {},
                "dof_last_w": diag_dof[-1] if diag_dof else {},
                "nop1g_last_w": diag_np[-1] if diag_np else {},
                "mod_last_w": diag_mod[-1] if diag_mod else {},
            }

        metrics_by_v = {}
        for v_name, qs in v_arrays.items():
            metrics_by_v[v_name] = time_score(dummy, registry["TIME"][key], forecast_dataset=lambda _ds, q=qs: iter(q))

        results["tasks"][key] = {"windows": window_counts[key], "metrics": metrics_by_v, "n_val": int(n_val), "td": bool(td), "diag": diag_info}
        results["fallback_stats"] = dict(fb_stats)
        out_path.write_text(json.dumps(results, indent=2, default=str) + "\n")
        shutil.rmtree(sdir, ignore_errors=True)
        gc.collect()

        c3l = metrics_by_v["C3_large"]["MASE"]
        print(
            f"  SCORED [{idx_t:2d}/{n_tasks}] {key:<30} | S6_p9={100*(1-metrics_by_v['AION_large_S6_p9']['MASE']/c3l):+5.2f}% "
            f"| S6_plus={100*(1-metrics_by_v['AION_large_S6_plus']['MASE']/c3l):+5.2f}% "
            f"| S7_soft={100*(1-metrics_by_v['AION_large_S7_soft']['MASE']/c3l):+5.2f}%",
            flush=True,
        )

    print(f"\nP116_TIME98_SHARD{args.shard_idx}_DONE ({time.perf_counter() - t_start:.1f}s) | fb={dict(fb_stats)}", flush=True)


if __name__ == "__main__":
    main()
