#!/usr/bin/env python3
"""Phase 10B Sharded Worker: GIFT-Eval (97 tasks x 5 sizes) with S7_v1, S7_v2 (DOF-aware), TX2_gift, PTFM_r1."""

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
import torch

from p115_common import (
    apply_online_residual_correction,
    fit_s7_online_rolling,
    is_subdaily_freq,
    DECILES,
    MAX_INPUT_LEN,
    PARAM_CAPS,
    PROTOCOL_FILE,
    SIZES_ALL,
    TASKS_FILE,
    build_ptfm_r1_predictor,
    build_tirex2_predictor,
    compute_family_router_v3,
    compute_val_mase,
    fit_logmase_horizon_binned,
    fit_s7_eb,
    fit_s7_eb_v2,
    freq_to_period,
    pool_task_list,
    pool_task_list_hweights,
    resolve_ckpt_dir,
    safe_needs_differencing,
    task_slug,
    unwrap_target,
)
from p115_models import (
    build_c2_array_predictor,
    build_fm25_predictor,
    build_fs_predictor,
    build_t0_predictors,
    build_toto2_predictor,
    make_stat_fns,
)
from score_attention_publisher import PublisherPredictor, rolling_inputs
from score_task import gift_score


def build_multi_window_val_fold(raw_calls: list[tuple[list[np.ndarray], int]], freq: str) -> dict:
    if not raw_calls:
        return {"suite": "GIFT-Eval", "H_val": 0, "n_val": 0, "n_items_orig": 0, "freq": freq, "period": freq_to_period(freq), "ctx": [], "y_true": []}

    H_test = int(raw_calls[0][1])
    # All later origins can include targets for earlier predictions.
    # Fit the shared router on the pre-test prefix only.
    all_items = list(raw_calls[0][0])

    eligible = [arr for arr in all_items if arr.shape[-1] >= 24 and np.isfinite(arr).any(axis=-1).all()]
    if not eligible:
        return {"suite": "GIFT-Eval", "H_val": 0, "n_val": 0, "n_items_orig": 0, "freq": freq, "period": freq_to_period(freq), "ctx": [], "y_true": []}

    min_L = min(a.shape[-1] for a in eligible)
    H_val = H_test if min_L >= 2 * H_test + 16 else max(1, min(H_test, min_L // 3))
    final_items = [a for a in eligible if a.shape[-1] >= H_val + 16 and np.isfinite(a[:, :-H_val]).any(axis=-1).all()]
    if not final_items:
        return {"suite": "GIFT-Eval", "H_val": 0, "n_val": 0, "n_items_orig": 0, "freq": freq, "period": freq_to_period(freq), "ctx": [], "y_true": []}

    n_items_orig = int(len(final_items))
    val_ctx, val_true = [], []
    if len(final_items) < 32:
        for a in final_items:
            L = a.shape[-1]
            for offset in (1, 2, 3, 4):
                if L >= (offset + 1) * H_val + 16:
                    end_ctx = L - offset * H_val
                    end_true = L - (offset - 1) * H_val if offset > 1 else L
                    ctx_o = a[:, :end_ctx]
                    if np.isfinite(ctx_o).any(axis=-1).all():
                        val_ctx.append(ctx_o[:, -MAX_INPUT_LEN:].copy())
                        val_true.append(a[:, end_ctx:end_true].copy())
    else:
        if len(final_items) > 64:
            idx = np.linspace(0, len(final_items) - 1, 64, dtype=int)
            final_items = [final_items[int(j)] for j in idx]
        val_ctx = [a[:, :-H_val][:, -MAX_INPUT_LEN:].copy() for a in final_items]
        val_true = [a[:, -H_val:].copy() for a in final_items]

    return {
        "suite": "GIFT-Eval", "H_val": int(H_val), "n_val": len(val_ctx), "n_items_orig": n_items_orig,
        "freq": freq, "period": freq_to_period(freq), "ctx": val_ctx, "y_true": val_true,
    }


class Chronos3Gift10BRunner(PublisherPredictor):
    def __init__(self, spec, parent, adapter, device):
        super().__init__(spec, parent, adapter, device)
        self.size = getattr(self, "size", spec["size"])
        self.recording = False
        self.call_batches = []
        self.raw_calls = []
        self.raw_orig_lens = []
        self.causal_targets_by_w = {}
        self.cur_freq = ""
        self.gift_min_batch = self.batch_size
        self.gift_channel_counts = [0, 0]

    def reset_recording(self, record_inputs: bool):
        self.recording = record_inputs
        self.call_batches = []
        self.raw_calls = []
        self.raw_orig_lens = []
        self.causal_targets_by_w = {}

    def _predict_quantiles_oom(self, inputs, prediction_length, batch_size, *, cross_learning, context_length, trend_differencing) -> list[np.ndarray]:
        cur_bs = max(1, int(batch_size))
        while True:
            try:
                quantiles, _ = self.pipeline.predict_quantiles(
                    inputs=inputs, prediction_length=prediction_length, quantile_levels=DECILES,
                    batch_size=cur_bs, context_length=context_length, cross_learning=cross_learning,
                    trend_differencing=trend_differencing, clip_nonnegative=True, snap_integers=True,
                )
                return [q.float().cpu().numpy() for q in quantiles]
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise

    def predict_histories(self, histories, dataset, batch_size, *, cross_learning=None):
        H = int(dataset.prediction_length)
        self.cur_freq = str(getattr(dataset, "freq", ""))
        cur_bs = int(batch_size)
        while True:
            try:
                x0_list = super().predict_histories(histories, dataset, cur_bs, cross_learning=cross_learning)
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise

        self.call_batches.append([q.astype(np.float32) for q in x0_list])
        if self.recording:
            w_cur = len(self.raw_calls)
            arr2d_all, lens_w, ct_w = [], [], {}
            for s, h in enumerate(histories):
                orig = unwrap_target(h).astype(np.float32, copy=True)
                a2 = orig[None, :].copy() if orig.ndim == 1 else orig.copy()
                L_w = int(a2.shape[-1])
                lens_w.append(L_w)
                for k in range(w_cur):
                    L_k = int(self.raw_orig_lens[k][s])
                    if L_w >= L_k + H:
                        ct_w[(s, k)] = a2[:, L_k : L_k + H].copy()
                arr2d_all.append(a2[:, -MAX_INPUT_LEN:].copy())
            self.raw_calls.append((arr2d_all, H))
            self.raw_orig_lens.append(lens_w)
            if ct_w:
                self.causal_targets_by_w[w_cur] = ct_w
        return x0_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("VALIDATION first_origin_v1", flush=True)
    print(f"=== Phase 116 GIFT-97 Shard {args.shard_idx}/{args.num_shards} ===", flush=True)
    fb_stats = defaultdict(int)
    registry = json.loads(TASKS_FILE.read_text())
    protocol = json.loads(PROTOCOL_FILE.read_text())
    sp = protocol["GIFT-Eval"]

    all_keys = sorted(registry["GIFT-Eval"].keys())
    assert len(all_keys) == 97, f"Expected 97 GIFT-Eval tasks, got {len(all_keys)}"
    tasks_shard = all_keys[args.shard_idx :: args.num_shards]
    n_tasks = len(tasks_shard)

    cache_root = Path(f"/scratch/p116_gift97_cache_s{args.shard_idx}")
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(f"/scratch/p116_gift97_shard{args.shard_idx}.json")

    val_mase_table = defaultdict(dict)
    val_n_table, window_counts = {}, {}

    # 1) Chronos-3 all 5 sizes (raw ONLY)
    for sz in SIZES_ALL:
        ckpt_dir = resolve_ckpt_dir(sz)
        init_spec = {
            "size": sz, "parameter_cap": PARAM_CAPS[sz], "parent_revision": ckpt_dir.name,
            "chronos_forecasting_version": "3.0.0", "inference_dtype": sp["inference_dtype"],
            "batch_size": int(sp["batch_size"]), "context_length": sp["context_length"],
            "cross_learning": bool(sp["cross_learning"]), "known_future_covariates": True,
            "minimum_task_count": 295,
        }
        runner = Chronos3Gift10BRunner(init_spec, ckpt_dir, None, "cuda")
        extract = (sz == "large")
        print(f"\n--- C3_{sz} (GIFT shard {args.shard_idx}, N={n_tasks}) ---", flush=True)
        for idx_t, key in enumerate(tasks_shard, 1):
            sdir = task_slug(cache_root, key)
            sdir.mkdir(parents=True, exist_ok=True)
            runner.reset_recording(record_inputs=extract)
            gift_score(runner, registry["GIFT-Eval"][key], forecast_dataset=runner.predict_gift_dataset)
            out_raw = [q for series in zip(*runner.call_batches, strict=True) for q in series]
            pickle.dump(out_raw, (sdir / f"c3_{sz}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)

            if extract:
                pickle.dump({"calls": runner.raw_calls, "orig_lens_ws": runner.raw_orig_lens, "causal_targets_by_w": runner.causal_targets_by_w}, (sdir / "raw_calls.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                window_counts[key] = len(runner.raw_calls)
                val_fold = build_multi_window_val_fold(runner.raw_calls, runner.cur_freq)
                val_n_table[key] = int(val_fold["n_val"])
            else:
                val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))

            period, n_val = int(val_fold["period"]), int(val_fold["n_val"])
            if n_val > 0 and val_fold["ctx"]:
                val_inputs = [{"target": a[0] if a.shape[0] == 1 else a} for a in val_fold["ctx"]]
                td = safe_needs_differencing(val_fold["freq"])
                qv = runner._predict_quantiles_oom(
                    val_inputs, int(val_fold["H_val"]), runner.batch_size,
                    cross_learning=runner.cross_learning, context_length=runner.context_length,
                    trend_differencing=td,
                )
                qv_f32 = [q.astype(np.float32) for q in qv]
                pickle.dump(qv_f32, (sdir / f"val_c3_{sz}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                val_mase_table[key][f"C3_{sz}"] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], qv_f32, period)
                if extract:
                    val_fold["fb_anchor"] = qv_f32
            else:
                val_mase_table[key][f"C3_{sz}"] = None
                if extract:
                    val_fold["fb_anchor"] = []

            if extract:
                pickle.dump(val_fold, (sdir / "val_fold.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
            runner.reset_recording(record_inputs=False)
            print(f"  [C3_{sz} {idx_t:2d}/{n_tasks}] {key:<32} n_val={val_n_table[key]:3d} raw={val_mase_table[key][f'C3_{sz}']}", flush=True)

        del runner
        gc.collect()
        torch.cuda.empty_cache()

    def _run_cached(mkey, mtag, pred_fn, sub_keys=None):
        t_keys = sub_keys or tasks_shard
        for idx_t, key in enumerate(t_keys, 1):
            sdir = task_slug(cache_root, key)
            c3_l = pickle.load((sdir / "c3_large.pkl").open("rb"))
            raw_calls = pickle.load((sdir / "raw_calls.pkl").open("rb"))["calls"]
            val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))
            period = int(val_fold["period"])
            raw_items = [arr for series in zip(*[c[0] for c in raw_calls], strict=True) for arr in series]
            H = int(raw_calls[0][1])
            preds = pred_fn(raw_items, H, c3_l, period)
            pickle.dump(preds, (sdir / f"{mkey}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
            if int(val_fold["n_val"]) > 0 and val_fold["fb_anchor"]:
                qv = pred_fn(val_fold["ctx"], int(val_fold["H_val"]), val_fold["fb_anchor"], period)
                pickle.dump(qv, (sdir / f"val_{mkey}.pkl").open("wb"), protocol=pickle.HIGHEST_PROTOCOL)
                val_mase_table[key][mtag] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], qv, period)
            else:
                val_mase_table[key][mtag] = None
            print(f"  [{mtag} {idx_t:2d}/{len(t_keys)}] {key:<32} val={val_mase_table[key][mtag]}", flush=True)

    # 2) STAT experts (drop LocalCov_cond)
    stat_fns = make_stat_fns(fb_stats)
    _run_cached("stat_rf", "STAT_ridge_fourier", stat_fns["STAT_ridge_fourier"])
    _run_cached("stat_th", "STAT_damped_theta", stat_fns["STAT_damped_theta"])

    # 3) TiRex-2-gifteval-zs + PatchTST-FM-r1 (Apache-2.0, zero-shot clean)
    tx_mod, tx_fn = build_tirex2_predictor("NX-AI/TiRex-2-gifteval-zs", fb_stats)
    _run_cached("tx2", "TX2_gift", tx_fn)
    del tx_mod; gc.collect(); torch.cuda.empty_cache()

    pt_mod, pt_fn = build_ptfm_r1_predictor(fb_stats)
    _run_cached("ptfm", "PTFM_r1", pt_fn)
    del pt_mod; gc.collect(); torch.cuda.empty_cache()

    # 4) C2, T0, FS, FM25, TT2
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

    # 5) Score all shard tasks x 5 sizes
    class DummyPred:
        size = "large"
        device = "cuda"
        batch_size = 128
        context_length = None
        cross_learning = True

    dummy = DummyPred()
    stat_set = {"STAT_ridge_fourier", "STAT_damped_theta"}
    results = {"validation": "first_origin_v1", "suite": "GIFT-Eval", "shard_idx": args.shard_idx, "num_shards": args.num_shards, "tasks": {}, "fallback_stats": dict(fb_stats)}

    for idx_t, key in enumerate(tasks_shard, 1):
        sdir = task_slug(cache_root, key)
        c3_by_sz = {sz: pickle.load((sdir / f"c3_{sz}.pkl").open("rb")) for sz in SIZES_ALL}
        c2_q = pickle.load((sdir / "c2_raw.pkl").open("rb"))
        tx2_q = pickle.load((sdir / "tx2.pkl").open("rb"))
        ptfm_q = pickle.load((sdir / "ptfm.pkl").open("rb"))
        rf_q = pickle.load((sdir / "stat_rf.pkl").open("rb"))
        th_q = pickle.load((sdir / "stat_th.pkl").open("rb"))
        t0_ns_q = pickle.load((sdir / "t0_nosym.pkl").open("rb"))
        fs_q = pickle.load((sdir / "fs.pkl").open("rb"))
        fm25_q = pickle.load((sdir / "fm25.pkl").open("rb"))
        tt_q = pickle.load((sdir / "tt.pkl").open("rb"))
        val_fold = pickle.load((sdir / "val_fold.pkl").open("rb"))
        rc_obj = pickle.load((sdir / "raw_calls.pkl").open("rb"))
        rc_calls = rc_obj["calls"]
        W_g = len(rc_calls)
        n_series_g = len(rc_calls[0][0])
        rolling_histories_g = [[rc_calls[w][0][s] for w in range(W_g)] for s in range(n_series_g)]
        orig_lens_sw_g = [[int(rc_obj["orig_lens_ws"][w][s]) for w in range(W_g)] for s in range(n_series_g)]
        ct_by_w_g = rc_obj["causal_targets_by_w"]
        is_subd_g = is_subdaily_freq(val_fold["freq"])

        period = int(val_fold["period"])
        td = safe_needs_differencing(val_fold["freq"])
        n_val = int(val_fold["n_val"])
        verrs = dict(val_mase_table[key])
        H_test = int(c3_by_sz["large"][0].shape[1])
        t0_sym_q = pickle.load((sdir / "t0_sym.pkl").open("rb")) if (td and (sdir / "t0_sym.pkl").exists()) else t0_ns_q

        if n_val > 0:
            vc3_by_sz = {sz: pickle.load((sdir / f"val_c3_{sz}.pkl").open("rb")) for sz in SIZES_ALL}
            vc2_q = pickle.load((sdir / "val_c2_raw.pkl").open("rb"))
            vtx2_q = pickle.load((sdir / "val_tx2.pkl").open("rb"))
            vptfm_q = pickle.load((sdir / "val_ptfm.pkl").open("rb"))
            vrf_q = pickle.load((sdir / "val_stat_rf.pkl").open("rb"))
            vth_q = pickle.load((sdir / "val_stat_th.pkl").open("rb"))
            vt0_ns_q = pickle.load((sdir / "val_t0_nosym.pkl").open("rb"))
            vfs_q = pickle.load((sdir / "val_fs.pkl").open("rb"))
            vfm25_q = pickle.load((sdir / "val_fm25.pkl").open("rb"))
            vtt_q = pickle.load((sdir / "val_tt.pkl").open("rb"))
            vt0_sym_q = pickle.load((sdir / "val_t0_sym.pkl").open("rb")) if (td and (sdir / "val_t0_sym.pkl").exists()) else vt0_ns_q
        else:
            vc3_by_sz = {sz: [] for sz in SIZES_ALL}
            vc2_q, vtx2_q, vptfm_q, vrf_q, vth_q, vt0_ns_q, vt0_sym_q, vfs_q, vfm25_q, vtt_q = [[] for _ in range(10)]

        v_arrays = {"TX2_gift": tx2_q, "PTFM_r1": ptfm_q}
        diag_info = {}
        for sz in SIZES_ALL:
            ref_name = f"C3_{sz}"
            v_arrays[ref_name] = c3_by_sz[sz]

            old_names = [ref_name]
            old_lists = [c3_by_sz[sz]]
            old_vlists = [vc3_by_sz[sz]]
            c3_fam_old = [ref_name]

            sub_gates_v1 = None
            sub_gates_v2 = None
            if sz == "large":
                lb_q = pool_task_list([c3_by_sz["large"], c3_by_sz["base"]], [0.5, 0.5])
                if n_val > 0:
                    vlb_q = pool_task_list([vc3_by_sz["large"], vc3_by_sz["base"]], [0.5, 0.5])
                    verrs["C3_lb_5050"] = compute_val_mase(val_fold["ctx"], val_fold["y_true"], vlb_q, period)
                else:
                    vlb_q = []
                    verrs["C3_lb_5050"] = None
                old_names.extend(["C3_base", "C3_small", "C3_lb_5050"])
                old_lists.extend([c3_by_sz["base"], c3_by_sz["small"], lb_q])
                old_vlists.extend([vc3_by_sz["base"], vc3_by_sz["small"], vlb_q])
                c3_fam_old.extend(["C3_base", "C3_small", "C3_lb_5050"])
                sub_gates_v1 = {"C3_base": 0.96, "C3_small": 0.96, "C3_lb_5050": 0.985}
                sub_gates_v2 = {"C3_base": 0.94, "C3_small": 0.92, "C3_lb_5050": 0.97}

            s6_aux_n = ["T0_gamma_nosym", "FS_flowstate_18M", "FM25_timesfm25", "TT_toto2_2p5B", "STAT_ridge_fourier", "STAT_damped_theta"]
            s6_aux_l = [t0_ns_q, fs_q, fm25_q, tt_q, rf_q, th_q]
            s6_aux_vl = [vt0_ns_q, vfs_q, vfm25_q, vtt_q, vrf_q, vth_q]
            if td:
                s6_aux_n.append("T0_gamma_sym")
                s6_aux_l.append(t0_sym_q)
                s6_aux_vl.append(vt0_sym_q)

            # 1) S6_p9 baseline
            s6_n, s6_l, s6_vl = old_names + s6_aux_n, old_lists + s6_aux_l, old_vlists + s6_aux_vl
            fams_s6 = {
                "C3": c3_fam_old, "T0": ["T0_gamma_nosym", "T0_gamma_sym"] if td else ["T0_gamma_nosym"],
                "FS": ["FS_flowstate_18M"], "FM25": ["FM25_timesfm25"], "Toto2": ["TT_toto2_2p5B"],
                "STAT": ["STAT_ridge_fourier", "STAT_damped_theta"],
            }
            wr3 = compute_family_router_v3(verrs, s6_n, fams_s6, n_val, beta=20.0, guard_mult=1.06, gates=sub_gates_v1, ref_key=ref_name)
            _, whk_p9, _ = fit_logmase_horizon_binned(val_fold, verrs, s6_vl, s6_n, wr3, H_test, gates=sub_gates_v1, ref_key=ref_name, stat_names=stat_set, stat_max_mult=1.50)
            v_arrays[f"AION_{sz}_S6_p9"] = pool_task_list_hweights(s6_l, whk_p9)

            # 2) S7_v1 & S7_v2 (+ C2_raw + TX2_gift + PTFM_r1)
            full_n = s6_n + ["C2_raw", "TX2_gift", "PTFM_r1"]
            full_l = s6_l + [c2_q, tx2_q, ptfm_q]
            full_vl = s6_vl + [vc2_q, vtx2_q, vptfm_q]
            fams_full = {**fams_s6, "C2": ["C2_raw"], "TX2": ["TX2_gift"], "PTFM": ["PTFM_r1"]}

            _, whk_v1, _, info_v1 = fit_s7_eb(
                val_fold, verrs, full_vl, full_n, fams_full, H_test,
                ref_key=ref_name, sub_gates=sub_gates_v1, stat_names=stat_set, stat_max_mult=0.90,
            )
            v_arrays[f"AION_{sz}_S7_v1"] = pool_task_list_hweights(full_l, whk_v1)

            wg_v2, whk_v2, _, info_v2 = fit_s7_eb_v2(
                val_fold, verrs, full_vl, full_n, fams_full, H_test,
                ref_key=ref_name, sub_gates=sub_gates_v2, stat_names=stat_set, stat_max_mult=0.90,
                min_n_eff=6, t_ens_min=1.5, eb_scale=0.75, sub_t_min=2.0, use_n_items_orig=True,
            )
            p_v2 = pool_task_list_hweights(full_l, whk_v2)
            v_arrays[f"AION_{sz}_S7_v2"] = p_v2
            v_arrays[f"AION_{sz}_S7_subdaily"] = p_v2 if is_subd_g else c3_by_sz[sz]

            fit_kw_g = dict(sub_gates=sub_gates_v2, stat_names=stat_set, stat_max_mult=0.90,
                            min_n_eff=6, t_ens_min=1.5, eb_scale=0.75, sub_t_min=2.0, use_n_items_orig=True)
            p_on, diag_on = fit_s7_online_rolling(
                val_fold, dict(zip(full_n, full_vl, strict=True)),
                rolling_histories_g, orig_lens_sw_g, dict(zip(full_n, full_l, strict=True)),
                full_n, fams_full, H_test, ref_key=ref_name, n_series=n_series_g, n_windows=W_g,
                fit_kwargs=fit_kw_g, causal_targets_by_w=ct_by_w_g, history_tail_max=MAX_INPUT_LEN,
            )
            v_arrays[f"AION_{sz}_S7_online"] = p_on
            v_arrays[f"AION_{sz}_S7_online_subd"] = p_on if is_subd_g else c3_by_sz[sz]

            # Flat/nighttime-zero completed-window guard (eliminates solar/10T/short degenerate windows)
            p_on_fg, diag_fg = fit_s7_online_rolling(
                val_fold, dict(zip(full_n, full_vl, strict=True)),
                rolling_histories_g, orig_lens_sw_g, dict(zip(full_n, full_l, strict=True)),
                full_n, fams_full, H_test, ref_key=ref_name, n_series=n_series_g, n_windows=W_g,
                fit_kwargs=fit_kw_g, causal_targets_by_w=ct_by_w_g, history_tail_max=MAX_INPUT_LEN,
                min_target_std=1e-6,
            )
            v_arrays[f"AION_{sz}_S7_online_fg"] = p_on_fg
            v_arrays[f"AION_{sz}_S7_online_fg_subd"] = p_on_fg if is_subd_g else c3_by_sz[sz]

            # Tighter DOF-aware gating + flat guard
            fit_kw_gt = dict(sub_gates=sub_gates_v2, stat_names=stat_set, stat_max_mult=0.90,
                             min_n_eff=8, t_ens_min=2.0, eb_scale=1.0, sub_t_min=2.5, use_n_items_orig=True)
            p_on_fgt, diag_fgt = fit_s7_online_rolling(
                val_fold, dict(zip(full_n, full_vl, strict=True)),
                rolling_histories_g, orig_lens_sw_g, dict(zip(full_n, full_l, strict=True)),
                full_n, fams_full, H_test, ref_key=ref_name, n_series=n_series_g, n_windows=W_g,
                fit_kwargs=fit_kw_gt, causal_targets_by_w=ct_by_w_g, history_tail_max=MAX_INPUT_LEN,
                min_target_std=1e-6,
            )
            v_arrays[f"AION_{sz}_S7_online_fg_tight"] = p_on_fgt

            # Flat guard + NO sub-size contamination (C3_base/C3_small/C3_lb_5050 removed from large)
            drop_sub = {"C3_base", "C3_small", "C3_lb_5050"} if sz == "large" else set()
            ns_idx = [i for i, n in enumerate(full_n) if n not in drop_sub]
            ns_n = [full_n[i] for i in ns_idx]
            ns_l = [full_l[i] for i in ns_idx]
            ns_vl = [full_vl[i] for i in ns_idx]
            fams_ns = {fk: [x for x in fv if x not in drop_sub] for fk, fv in fams_full.items()}
            fams_ns = {fk: fv for fk, fv in fams_ns.items() if fv}
            fit_kw_gns = dict(sub_gates=None, stat_names=stat_set, stat_max_mult=0.90,
                              min_n_eff=6, t_ens_min=1.5, eb_scale=0.75, sub_t_min=2.0, use_n_items_orig=True)
            p_on_ns, diag_ns = fit_s7_online_rolling(
                val_fold, dict(zip(ns_n, ns_vl, strict=True)),
                rolling_histories_g, orig_lens_sw_g, dict(zip(ns_n, ns_l, strict=True)),
                ns_n, fams_ns, H_test, ref_key=ref_name, n_series=n_series_g, n_windows=W_g,
                fit_kwargs=fit_kw_gns, causal_targets_by_w=ct_by_w_g, history_tail_max=MAX_INPUT_LEN,
                min_target_std=1e-6,
            )
            v_arrays[f"AION_{sz}_S7_online_fg_nosub"] = p_on_ns
            diag_info[sz] = {"is_subdaily": bool(is_subd_g), "s7_v1": info_v1, "s7_v2": info_v2,
                             "fg_last_w": diag_fg[-1] if diag_fg else {}, "fgt_last_w": diag_fgt[-1] if diag_fgt else {},
                             "ns_last_w": diag_ns[-1] if diag_ns else {}}

        gift_rows_ram = None

        def _make_gift_gen(qs):
            def _gen(ds):
                nonlocal gift_rows_ram
                if gift_rows_ram is None:
                    grouped = [list(rows) for rows in rolling_inputs(ds.test_data.input, ds.test_data.windows)]
                    gift_rows_ram = [r for series in zip(*grouped, strict=True) for r in series]
                return zip(gift_rows_ram, qs, strict=True)
            return _gen

        metrics_by_v = {}
        for v_name, qs in v_arrays.items():
            metrics_by_v[v_name] = gift_score(dummy, registry["GIFT-Eval"][key], forecast_dataset=_make_gift_gen(qs))
        gift_rows_ram = None

        results["tasks"][key] = {"windows": window_counts[key], "metrics": metrics_by_v, "n_val": int(n_val), "n_items_orig": int(val_fold.get("n_items_orig", n_val)), "td": bool(td), "diag": diag_info}
        results["fallback_stats"] = dict(fb_stats)
        out_path.write_text(json.dumps(results, indent=2, default=str) + "\n")
        shutil.rmtree(sdir, ignore_errors=True)
        gc.collect()

        c3l = metrics_by_v["C3_large"]["MASE[0.5]"]
        print(
            f"  SCORED [{idx_t:2d}/{n_tasks}] {key:<32} | S6={100*(1-metrics_by_v['AION_large_S6_p9']['MASE[0.5]']/c3l):+6.2f}% "
            f"| S7_v1={100*(1-metrics_by_v['AION_large_S7_v1']['MASE[0.5]']/c3l):+6.2f}% "
            f"| S7_v2={100*(1-metrics_by_v['AION_large_S7_v2']['MASE[0.5]']/c3l):+6.2f}%",
            flush=True,
        )

    print(f"\nP116_GIFT97_SHARD{args.shard_idx}_DONE ({time.perf_counter() - t_start:.1f}s) | fb={dict(fb_stats)}", flush=True)


if __name__ == "__main__":
    main()
