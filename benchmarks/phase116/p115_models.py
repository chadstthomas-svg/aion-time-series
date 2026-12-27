#!/usr/bin/env python3
"""Phase 10A Shared Array-Mode Expert Inference Builders (100% Pure Apache-2.0)."""

from __future__ import annotations

import gc
import time
from collections import defaultdict

import numpy as np
import torch

from p115_common import (
    DECILES,
    STAT_MAX_LEN,
    apply_domain_postproc,
    clean_1d_causal,
    forecast_1d_damped_theta,
    forecast_1d_ridge_fourier,
    make_local_cov_fn,
    prepare_t0_raw_array,
    safe_needs_differencing,
)


def make_stat_fns(fb_stats: defaultdict):
    def _wrap(fn, name):
        def _pred(arr2d_list, H, fallback_q0, period=0):
            out = []
            for i, arr2d in enumerate(arr2d_list):
                if not np.isfinite(arr2d).any():
                    out.append(fallback_q0[i].copy())
                    continue
                arr_cut = arr2d[:, -STAT_MAX_LEN:]
                q_c = [fn(arr_cut[c], H, period) for c in range(arr_cut.shape[0])]
                q_stack = np.stack(q_c, axis=0)
                if q_stack.shape != (arr_cut.shape[0], H, 9) or not np.isfinite(q_stack).all():
                    fb_stats[f"{name}_nan_fb"] += 1
                    out.append(fallback_q0[i].copy())
                else:
                    out.append(apply_domain_postproc(q_stack, arr_cut, snap_int=True))
            return out
        return _pred

    return {
        "STAT_ridge_fourier": _wrap(forecast_1d_ridge_fourier, "rf"),
        "STAT_damped_theta": _wrap(forecast_1d_damped_theta, "th"),
        "LocalCov_cond": make_local_cov_fn(fb_stats),
    }


def build_c2_array_predictor(fb_stats: defaultdict):
    from chronos import Chronos2Pipeline

    t0 = time.perf_counter()
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda", dtype=torch.bfloat16)
    q_chk, _ = pipe.predict_quantiles(np.sin(np.linspace(0, 12, 128, dtype=np.float32))[None, None, :], prediction_length=12, quantile_levels=list(DECILES), batch_size=2, cross_learning=False, limit_prediction_length=False)
    assert len(q_chk) == 1 and q_chk[0].shape[-1] == 9
    print(f"  SMOKE_C2_OK ({time.perf_counter() - t0:.2f}s)", flush=True)

    MAX_CTX, MAX_C = 8192, 32

    def _run_bucket(items, C_cur, H):
        max_L = max((a.shape[-1] for _, a in items), default=16)
        cur_bs = 64 if (C_cur == 1 and max_L <= 2048) else (32 if C_cur <= 4 else 8)
        preds_map = {}
        pos = 0
        while pos < len(items):
            chunk = items[pos : pos + cur_bs]
            try:
                with torch.inference_mode():
                    quantiles, _ = pipe.predict_quantiles(
                        inputs=[a for _, a in chunk], prediction_length=H,
                        quantile_levels=list(DECILES), batch_size=len(chunk),
                        context_length=MAX_CTX, cross_learning=False, limit_prediction_length=False,
                    )
                for (orig_i, _), qt in zip(chunk, quantiles, strict=True):
                    preds_map[orig_i] = qt.detach().float().cpu().numpy()
                pos += len(chunk)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise
        return preds_map

    def predict_fn(arr2d_list, H, fallback_q0, _period=0):
        N = len(arr2d_list)
        out = [None] * N
        by_c = defaultdict(list)
        for i, arr2d in enumerate(arr2d_list):
            if not np.isfinite(arr2d).any():
                out[i] = fallback_q0[i].copy()
            else:
                a_clean = np.where(np.isinf(arr2d[:, -MAX_CTX:]), np.nan, arr2d[:, -MAX_CTX:]).astype(np.float32, copy=False)
                if a_clean.shape[-1] < 2:
                    a_clean = np.pad(a_clean, ((0, 0), (2 - a_clean.shape[-1], 0)), mode="edge")
                by_c[int(a_clean.shape[0])].append((i, a_clean))
        for C, items in by_c.items():
            try:
                preds_map = _run_bucket(items, C, H)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and C > MAX_C:
                    torch.cuda.empty_cache()
                    preds_map = {orig_i: [] for orig_i, _ in items}
                    for s in range(0, C, MAX_C):
                        e = min(C, s + MAX_C)
                        sub_map = _run_bucket([(orig_i, a[s:e]) for orig_i, a in items], e - s, H)
                        for orig_i, _ in items:
                            preds_map[orig_i].append(sub_map[orig_i])
                    preds_map = {orig_i: np.concatenate(parts, axis=0) for orig_i, parts in preds_map.items()}
                else:
                    raise
            for orig_i, _ in items:
                q_arr = np.asarray(preds_map[orig_i], dtype=np.float32)
                if q_arr.shape != (C, H, 9) or not np.isfinite(q_arr).all():
                    fb_stats["c2_nan_fb"] += 1
                    out[orig_i] = fallback_q0[orig_i].copy()
                else:
                    out[orig_i] = apply_domain_postproc(q_arr, arr2d_list[orig_i])
        return out

    return pipe, predict_fn


def build_t0_predictors(fb_stats: defaultdict):
    from t0 import T0Forecaster, batch_series

    t0 = time.perf_counter()
    model = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma")
    if hasattr(model, "to"):
        model = model.to("cuda")
    model.eval()
    ctx_b, mask_b, gids_b = batch_series([np.sin(np.linspace(0, 8, 96, dtype=np.float32))])
    with torch.inference_mode():
        o_t = model.predict(ctx_b, horizon=12, quantile_levels=list(DECILES), mask=mask_b, group_ids=gids_b)
    q_chk = np.asarray(o_t.quantiles.detach().float().cpu().numpy() if torch.is_tensor(o_t.quantiles) else o_t.quantiles)
    assert q_chk.shape == (1, 12, 9) and np.isfinite(q_chk).all()
    print(f"  SMOKE_T0_OK ({time.perf_counter() - t0:.2f}s)", flush=True)

    MAX_VARIATES, MAX_CTX = 32, 4096

    def _run_var_group(items, C_eff, H, sym_avg):
        sorted_items = sorted(items, key=lambda x: x[1].shape[-1])
        res_map = {}
        pos = 0
        max_L_all = max((a.shape[-1] for _, a in sorted_items), default=128)
        cur_bs = (16 if (C_eff == 1 and max_L_all <= 2048) else (6 if C_eff <= 8 else 3)) if sym_avg else (32 if (C_eff == 1 and max_L_all <= 2048) else (8 if C_eff <= 8 else 4))
        while pos < len(sorted_items):
            chunk = sorted_items[pos : pos + cur_bs]
            ctx_b, mask_b, gids_b = batch_series([a[0] if C_eff == 1 else a for _, a in chunk])
            try:
                with torch.inference_mode():
                    out_obj = model.predict(
                        ctx_b, horizon=H, quantile_levels=list(DECILES),
                        mask=mask_b, group_ids=gids_b,
                        trim_leading_missing=True, symmetric_averaging=sym_avg,
                        clip_nonnegative=True, snap_integers=True,
                    )
                qt = out_obj.quantiles
                q_np = np.asarray(qt.detach().float().cpu().numpy() if torch.is_tensor(qt) else qt, dtype=np.float32)
                for b, (orig_i, _) in enumerate(chunk):
                    res_map[orig_i] = q_np[b * C_eff : (b + 1) * C_eff]
                pos += len(chunk)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise
        return res_map

    def _make_fn(sym_avg: bool):
        def predict_fn(arr2d_list, H, fallback_q0, _period=0):
            N = len(arr2d_list)
            out = [None] * N
            by_c = defaultdict(list)
            for i, arr2d in enumerate(arr2d_list):
                if not np.isfinite(arr2d).any():
                    out[i] = fallback_q0[i].copy()
                else:
                    by_c[int(arr2d.shape[0])].append((i, prepare_t0_raw_array(arr2d, max_len=MAX_CTX)))
            for C, items in by_c.items():
                if C <= MAX_VARIATES:
                    preds_map = _run_var_group(items, C, H, sym_avg)
                else:
                    slices = [(orig_i, []) for orig_i, _ in items]
                    for s in range(0, C, MAX_VARIATES):
                        e = min(C, s + MAX_VARIATES)
                        sub_map = _run_var_group([(orig_i, a[s:e]) for orig_i, a in items], e - s, H, sym_avg)
                        for idx_k, (orig_i, _) in enumerate(items):
                            slices[idx_k][1].append(sub_map[orig_i])
                    preds_map = {orig_i: np.concatenate(parts, axis=0) for orig_i, parts in slices}
                for orig_i, _ in items:
                    q_arr = preds_map[orig_i]
                    if q_arr.shape != (C, H, 9) or not np.isfinite(q_arr).all():
                        fb_stats["t0_nan_fb"] += 1
                        out[orig_i] = fallback_q0[orig_i].copy()
                    else:
                        out[orig_i] = apply_domain_postproc(q_arr, arr2d_list[orig_i], snap_int=True)
            return out
        return predict_fn

    return model, _make_fn(False), _make_fn(True)


def build_fs_predictor(fb_stats: defaultdict):
    from tsfm_public import FlowStateForPrediction

    t0 = time.perf_counter()
    model = FlowStateForPrediction.from_pretrained("ibm-granite/granite-timeseries-flowstate-r1", revision="r1.1").to("cuda").eval()
    d_patch = int(getattr(model.config, "decoder_patch_len", 6))
    xt = torch.randn((2, 128, 1), device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        o_fs = model(xt, scale_factor=1.0, prediction_length=24, batch_first=True)
    qt = getattr(o_fs, "quantile_outputs", None)
    if qt is None:
        qt = o_fs.prediction_outputs
    assert qt.squeeze(-1).transpose(1, 2).shape == (2, 24, 9)
    print(f"  SMOKE_FS_OK ({time.perf_counter() - t0:.2f}s)", flush=True)

    MAX_CTX = 4096

    def _compute_sf(period: int, H: int) -> float:
        base_sf = (24.0 / float(period)) if period > 0 else 1.0
        max_safe_sf = max(0.05, min(6.0, 2048.0 / max(H + 16, 64)))
        return max(0.05, min(max_safe_sf, base_sf))

    def predict_fn(arr2d_list, H, fallback_q0, period=0):
        sf = _compute_sf(int(period), int(H))
        fl_est = max(1, int(d_patch / sf + 1e-6))
        h_req = H if H <= fl_est else (H + fl_est)
        N = len(arr2d_list)
        out = [None] * N
        flat_items = []
        valid_mask = [True] * N
        for i, arr2d in enumerate(arr2d_list):
            if not np.isfinite(arr2d).any():
                valid_mask[i] = False
                out[i] = fallback_q0[i].copy()
                continue
            for c in range(arr2d.shape[0]):
                c_arr = clean_1d_causal(arr2d[c], max_len=MAX_CTX)
                if c_arr.shape[-1] < 4:
                    c_arr = np.pad(c_arr, (4 - c_arr.shape[-1], 0), mode="edge")
                flat_items.append((i, c, c_arr))
        by_L = defaultdict(list)
        for item in flat_items:
            by_L[item[2].shape[-1]].append(item)
        ch_preds = {}
        for L_cur, grp in by_L.items():
            cur_bs = 64 if L_cur <= 2048 else 16
            pos = 0
            while pos < len(grp):
                chunk = grp[pos : pos + cur_bs]
                batch_t = torch.from_numpy(np.stack([x for _, _, x in chunk], axis=0)[:, :, None]).to("cuda", dtype=torch.float32)
                try:
                    with torch.inference_mode():
                        fc_out = model(batch_t, scale_factor=sf, prediction_length=h_req, batch_first=True)
                    q_ten = getattr(fc_out, "quantile_outputs", None)
                    if q_ten is None:
                        q_ten = fc_out.prediction_outputs
                    q_np = q_ten.squeeze(-1).transpose(1, 2).detach().float().cpu().numpy()[:, :H, :]
                    for b, (orig_i, c, _) in enumerate(chunk):
                        ch_preds[(orig_i, c)] = q_np[b]
                    pos += len(chunk)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        torch.cuda.empty_cache()
                        cur_bs = max(1, cur_bs // 2)
                        continue
                    raise
        for i, arr2d in enumerate(arr2d_list):
            if not valid_mask[i]:
                continue
            C = arr2d.shape[0]
            q_stack = np.stack([ch_preds[(i, c)] for c in range(C)], axis=0)
            if q_stack.shape != (C, H, 9) or not np.isfinite(q_stack).all():
                fb_stats["flowstate_nan_fb"] += 1
                out[i] = fallback_q0[i].copy()
            else:
                out[i] = apply_domain_postproc(q_stack, arr2d)
        return out

    return model, predict_fn


def build_fm25_predictor(fb_stats: defaultdict):
    import timesfm

    t0 = time.perf_counter()
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=False)
    compiled_cfg = None

    def ensure_compiled(ctx_cap: int, h_cap: int, bs: int):
        nonlocal compiled_cfg
        cfg_key = (int(ctx_cap), int(h_cap), int(bs))
        if cfg_key != compiled_cfg:
            model.compile(
                timesfm.ForecastConfig(
                    max_context=int(ctx_cap), max_horizon=int(h_cap), per_core_batch_size=int(bs),
                    normalize_inputs=True, use_continuous_quantile_head=True,
                    force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True,
                )
            )
            compiled_cfg = cfg_key

    ensure_compiled(128, 128, 2)
    pt_chk, qf_chk = model.forecast(horizon=24, inputs=[np.linspace(0, 1, 100), np.sin(np.linspace(0, 20, 67))])
    assert qf_chk.shape == (2, 24, 10) and np.isfinite(qf_chk).all()
    print(f"  SMOKE_FM25_OK ({time.perf_counter() - t0:.2f}s)", flush=True)

    MAX_CTX, MAX_STEP = 14336, 1024

    def predict_fn(arr2d_list, H, fallback_q0, _period=0):
        N = len(arr2d_list)
        out = [None] * N
        flat_items = []
        valid_mask = [True] * N
        for i, arr2d in enumerate(arr2d_list):
            if not np.isfinite(arr2d).any():
                valid_mask[i] = False
                out[i] = fallback_q0[i].copy()
                continue
            for c in range(arr2d.shape[0]):
                flat_items.append((i, c, clean_1d_causal(arr2d[c], max_len=MAX_CTX)))
        task_max_L = max((x.shape[-1] for _, _, x in flat_items), default=32)
        ctx_cap = min(MAX_CTX, max(32, ((task_max_L + 31) // 32) * 32))
        h_cap = min(MAX_STEP, max(128, ((min(H, MAX_STEP) + 127) // 128) * 128))
        cur_bs = 64 if ctx_cap <= 1024 else (32 if ctx_cap <= 4096 else 16)
        ch_preds = {}
        pos = 0
        while pos < len(flat_items):
            chunk = flat_items[pos : pos + cur_bs]
            inputs_1d = [x for _, _, x in chunk]
            try:
                if H <= MAX_STEP:
                    ensure_compiled(ctx_cap, h_cap, cur_bs)
                    with torch.inference_mode():
                        _pt, qf = model.forecast(horizon=H, inputs=inputs_1d)
                    q9_all = np.asarray(qf[:, :, 1:10], dtype=np.float32)
                else:
                    cur_ctx = [np.array(x, copy=True) for x in inputs_1d]
                    parts = [[] for _ in chunk]
                    done = 0
                    while done < H:
                        step_h = min(MAX_STEP, H - done)
                        step_in = [x[-MAX_CTX:] for x in cur_ctx]
                        step_L = max((x.shape[-1] for x in step_in), default=32)
                        ensure_compiled(min(MAX_CTX, max(32, ((step_L + 31) // 32) * 32)), min(MAX_STEP, max(128, ((step_h + 127) // 128) * 128)), cur_bs)
                        with torch.inference_mode():
                            _pt, qf = model.forecast(horizon=step_h, inputs=step_in)
                        q9_step = np.asarray(qf[:, :, 1:10], dtype=np.float32)
                        med_step = np.asarray(qf[:, :, 5], dtype=np.float32)
                        for b in range(len(chunk)):
                            parts[b].append(q9_step[b])
                            cur_ctx[b] = np.concatenate([cur_ctx[b], med_step[b]], axis=0)[-MAX_CTX:]
                        done += step_h
                    q9_all = np.stack([np.concatenate(p, axis=0) for p in parts], axis=0)
                for b, (orig_i, c, _) in enumerate(chunk):
                    ch_preds[(orig_i, c)] = q9_all[b]
                pos += len(chunk)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise
        for i, arr2d in enumerate(arr2d_list):
            if not valid_mask[i]:
                continue
            C = arr2d.shape[0]
            q_stack = np.stack([ch_preds[(i, c)] for c in range(C)], axis=0)
            if q_stack.shape != (C, H, 9) or not np.isfinite(q_stack).all():
                fb_stats["timesfm25_nan_fb"] += 1
                out[i] = fallback_q0[i].copy()
            else:
                out[i] = apply_domain_postproc(q_stack, arr2d)
        return out

    return model, predict_fn


def build_toto2_predictor(fb_stats: defaultdict):
    from toto2 import Toto2Model

    t0 = time.perf_counter()
    model = Toto2Model.from_pretrained("Datadog/Toto-2.0-2.5B").to("cuda").eval()
    patch_sz = int(getattr(model.config, "patch_size", 64))
    use_bf16 = True
    try:
        tgt = torch.randn(1, 2, 512, device="cuda")
        msk = torch.ones_like(tgt, dtype=torch.bool)
        sids = torch.zeros(1, 2, dtype=torch.long, device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            q_tst = model.forecast({"target": tgt, "target_mask": msk, "series_ids": sids}, horizon=24, decode_block_size=768, has_missing_values=False)
        assert tuple(q_tst.shape) == (9, 1, 2, 24) and torch.isfinite(q_tst).all()
    except Exception:
        use_bf16 = False
    print(f"  SMOKE_TT_OK (bf16={use_bf16}, {time.perf_counter() - t0:.2f}s)", flush=True)

    MAX_C_CHUNK = 32

    @torch.inference_mode()
    def _run_group(items, C_cur, H):
        sorted_items = sorted(items, key=lambda x: x[1].shape[-1])
        max_item_L = max((a.shape[-1] for _, a in sorted_items), default=64)
        target_bc = 64 if (max_item_L <= 2048 and H <= 64) else (32 if max_item_L <= 2048 else 16)
        cur_bs = max(1, target_bc // max(1, C_cur))
        preds_map = {}
        pos = 0
        while pos < len(sorted_items):
            chunk = sorted_items[pos : pos + cur_bs]
            max_L = max(a.shape[-1] for _, a in chunk)
            pad_L = max(patch_sz, ((max_L + patch_sz - 1) // patch_sz) * patch_sz)
            B = len(chunk)
            tgt = torch.zeros((B, C_cur, pad_L), dtype=torch.float32, device="cuda")
            mask = torch.zeros((B, C_cur, pad_L), dtype=torch.bool, device="cuda")
            for b, (_, a) in enumerate(chunk):
                L = a.shape[-1]
                t_np = np.asarray(a, dtype=np.float32)
                fin = np.isfinite(t_np)
                tgt[b, :, pad_L - L :] = torch.from_numpy(np.where(fin, t_np, 0.0)).to("cuda")
                mask[b, :, pad_L - L :] = torch.from_numpy(fin).to("cuda")
            sids = torch.zeros((B, C_cur), dtype=torch.long, device="cuda")
            has_missing = bool(not mask.all().item())
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    q_out = model.forecast({"target": tgt, "target_mask": mask, "series_ids": sids}, horizon=H, decode_block_size=768, has_missing_values=has_missing)
                q_np = q_out.permute(1, 2, 3, 0).detach().float().cpu().numpy().astype(np.float32, copy=False)
                for b, (orig_i, _) in enumerate(chunk):
                    preds_map[orig_i] = q_np[b]
                pos += len(chunk)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise
        return preds_map

    def predict_fn(arr2d_list, H, fallback_q0, _period=0):
        N = len(arr2d_list)
        out = [None] * N
        by_c = defaultdict(list)
        for i, arr2d in enumerate(arr2d_list):
            if not np.isfinite(arr2d).any():
                out[i] = fallback_q0[i].copy()
            else:
                by_c[int(arr2d.shape[0])].append((i, arr2d[:, -4096:]))
        for C, items in by_c.items():
            try:
                preds_map = _run_group(items, C, H)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and C > MAX_C_CHUNK:
                    torch.cuda.empty_cache()
                    preds_map = {orig_i: [] for orig_i, _ in items}
                    for s in range(0, C, MAX_C_CHUNK):
                        e = min(C, s + MAX_C_CHUNK)
                        sub_map = _run_group([(orig_i, a[s:e]) for orig_i, a in items], e - s, H)
                        for orig_i, _ in items:
                            preds_map[orig_i].append(sub_map[orig_i])
                    preds_map = {orig_i: np.concatenate(parts, axis=0) for orig_i, parts in preds_map.items()}
                else:
                    raise
            for orig_i, _ in items:
                q_arr = preds_map[orig_i]
                if q_arr.shape != (C, H, 9) or not np.isfinite(q_arr).all():
                    fb_stats["toto2_nan_fb"] += 1
                    out[orig_i] = fallback_q0[orig_i].copy()
                else:
                    out[orig_i] = apply_domain_postproc(q_arr, arr2d_list[orig_i])
        return out

    return model, predict_fn
