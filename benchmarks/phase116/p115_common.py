#!/usr/bin/env python3
"""Phase 10A Shared Apache-2.0 Infrastructure, Experts, LocalCov & S7 Empirical-Bayes Stacker."""

from __future__ import annotations

import gc
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from score_attention_publisher import DECILES, PublisherPredictor, needs_differencing
from tsfm_forecast.local_covariance import conditional as local_cov_conditional

SIZES_ALL = ("large", "base", "small", "mini", "tiny")
PARAM_CAPS = {
    "tiny": 2_000_000_000,
    "mini": 2_000_000_000,
    "small": 2_000_000_000,
    "base": 2_000_000_000,
    "large": 1507479406,
}
TASKS_FILE = Path("configs/chronos3-tasks.json")
PROTOCOL_FILE = Path("configs/chronos3-publisher-protocol.json")
COARSE_SEASONAL_RULES = {"W", "M", "ME", "MS", "BM", "BME", "BMS", "Q", "QE", "QS", "BQ", "BQE", "BQS", "A", "Y", "YE", "YS"}
Z_DECILES = np.array([-1.28155, -0.84162, -0.52440, -0.25335, 0.0, 0.25335, 0.52440, 0.84162, 1.28155], dtype=np.float64)
MAX_INPUT_LEN = 14336
STAT_MAX_LEN = 4096

TIME_24_TASKS = [
    "EWELD_Load/15T/short", "Australia_Solar/H/short", "Coastal_T_S/20T/medium", "ECDC_COVID/D/short",
    "Crypto/D/short", "Job_Claims/W/short", "Finland_Traffic/15T/short", "SG_Weather/D/short",
    "CPHL/H/long", "Oil_Price/B/short", "Commodity_Import/M/short", "NE_China_Wind/H/long",
    "Port_Activity/W/short", "Water_Quality_Darwin/15T/long", "WUI_Global/Q/short", "current_velocity/15T/long",
    "Commodity_Production/M/short", "epf_electricity_price/H/long", "azure2019_I/5T/short", "Auto_Production_SF/M/short",
    "Vehicle_Sales/M/short", "SG_Carpark/15T/long", "Supply_Chain_Location/D/short", "Online_Retail_2_UCI/D/short",
]

FEV_20_TASKS = [
    # 14 worst Phase 9C tasks
    "ecdc_ili", "jena_weather_1D", "rohlik_orders_1W", "favorita_transactions_1M", "M_DENSE_1D",
    "epf_be", "LOOP_SEATTLE_5T", "boomlet_285", "epf_pjm", "entsoe_30T",
    "epf_np", "ercot_1M", "uci_air_quality_1D", "favorita_transactions_1W",
    # 6 control/strong/covariate tasks
    "rohlik_sales_1W", "favorita_stores_1D", "solar_1W", "hierarchical_sales_1D", "rossmann_1D", "m5_1M",
]

GIFT_20_TASKS = [
    # 14 worst Phase 9D tasks
    "bizitobs_service/10S/medium", "bizitobs_service/10S/short", "bizitobs_application/10S/medium",
    "kdd_cup_2018/H/short", "solar/10T/short", "loop_seattle/D/short",
    "electricity/H/short", "m_dense/H/short", "m_dense/D/short", "us_births/W/short",
    "bizitobs_application/10S/long", "kdd_cup_2018/H/long", "hierarchical_sales/D/short", "ett1/D/short",
    # 6 strong/control tasks
    "bitbrains_fast_storage/5T/short", "solar/H/medium", "loop_seattle/H/medium",
    "car_parts/M/short", "m4_hourly/H/short", "electricity/W/short",
]


def resolve_ckpt_dir(size: str) -> Path:
    for root_base in (Path("/bench_full/checkpoints"), Path("/bench/checkpoints")):
        cand = root_base / size
        if cand.exists():
            subdirs = sorted(p for p in cand.iterdir() if p.is_dir())
            if subdirs:
                return subdirs[0]
    raise FileNotFoundError(f"Checkpoint directory not found for size='{size}'")


def task_slug(cache_root: Path, key: str) -> Path:
    return cache_root / key.replace("/", "__")


def freq_rule(freq: str | None) -> str:
    if not freq:
        return ""
    try:
        return pd.tseries.frequencies.to_offset(str(freq).strip()).rule_code.split("-", 1)[0]
    except Exception:
        return ""


def freq_to_period(freq: str | None) -> int:
    if not freq:
        return 0
    try:
        off = pd.tseries.frequencies.to_offset(str(freq).strip())
    except Exception:
        return 0
    rule = off.rule_code.split("-", 1)[0]
    n = int(getattr(off, "n", 1))
    if rule in ("T", "min"):
        return 1440 // n if (n > 0 and 1440 % n == 0 and n < 1440) else 0
    if rule in ("h", "H"):
        return 24 // n if (n > 0 and 24 % n == 0 and n < 24) else (24 if n == 1 else 0)
    if rule == "D":
        return 7 if n == 1 else 0
    if rule == "B":
        return 5 if n == 1 else 0
    if rule == "W":
        return 52 if n == 1 else 0
    if rule in ("M", "ME", "MS", "BM", "BME", "BMS"):
        return 12 if n == 1 else 0
    if rule in ("Q", "QE", "QS", "BQ", "BQE", "BQS"):
        return 4 if n == 1 else 0
    return 0


def safe_needs_differencing(freq: str | None) -> bool:
    if not freq:
        return False
    try:
        return bool(needs_differencing(freq))
    except Exception:
        return False


def unwrap_target(h) -> np.ndarray:
    return np.array(h["target"], copy=True) if isinstance(h, dict) else np.array(h, copy=True)


def rewrap_target(h, new_arr: np.ndarray):
    if not isinstance(h, dict):
        return np.array(new_arr, copy=True)
    return {**h, "target": np.array(new_arr, copy=True)}


def enforce_monotonic(arr: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite quantiles in {name}")
    return np.maximum.accumulate(arr, axis=-1).astype(np.float32, copy=False)


def apply_domain_postproc(q: np.ndarray, arr2d: np.ndarray, *, snap_int: bool = True) -> np.ndarray:
    out = np.asarray(q, dtype=np.float32).copy()
    for c in range(arr2d.shape[0]):
        fin = arr2d[c][np.isfinite(arr2d[c])]
        if fin.size == 0:
            continue
        if np.all(fin >= 0.0):
            out[c] = np.maximum(out[c], 0.0)
        if snap_int and np.all(fin == np.round(fin)):
            out[c] = np.round(out[c])
    return np.maximum.accumulate(out, axis=-1).astype(np.float32, copy=False)


def clean_1d_causal(arr: np.ndarray, max_len: int | None = None) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float32)
    if max_len is not None and v.shape[-1] > max_len:
        v = v[-max_len:]
    if not np.isfinite(v).any():
        return np.zeros(max(2, v.size), dtype=np.float32)
    s = pd.Series(v).replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    out = s.to_numpy(dtype=np.float32)
    if out.size < 2:
        out = np.pad(out, (2 - out.size, 0), mode="edge")
    return out


def prepare_t0_raw_array(arr2d: np.ndarray, max_len: int) -> np.ndarray:
    v = np.asarray(arr2d[:, -max_len:], dtype=np.float32).copy()
    v = np.where(np.isinf(v), np.nan, v)
    for c in range(v.shape[0]):
        if not np.isfinite(v[c]).any():
            v[c] = 0.0
    if v.shape[-1] < 2:
        v = np.pad(v, ((0, 0), (2 - v.shape[-1], 0)), mode="edge")
    return v


def channel_denom(y_c: np.ndarray, period: int) -> float:
    yc = np.asarray(y_c, dtype=np.float64)
    p = max(1, int(period))
    if yc.size > p:
        d_s = np.abs(yc[p:] - yc[:-p])
        d_fin = d_s[np.isfinite(d_s)]
        if d_fin.size > 0 and float(np.mean(d_fin)) > 1e-8:
            return float(np.mean(d_fin))
    if yc.size > 1:
        d_1 = np.abs(np.diff(yc))
        d_fin = d_1[np.isfinite(d_1)]
        if d_fin.size > 0 and float(np.mean(d_fin)) > 1e-8:
            return float(np.mean(d_fin))
    return 1.0


def compute_item_mases(ctx_list: list[np.ndarray], y_true_list: list[np.ndarray], q_pred_list: list[np.ndarray], period: int) -> np.ndarray:
    """Return 1D log-MASE score per item-channel."""
    out = []
    for ctx, yt, qp in zip(ctx_list, y_true_list, q_pred_list, strict=True):
        q50 = qp[:, :, 4]
        for c in range(ctx.shape[0]):
            yt_c = np.asarray(yt[c], dtype=np.float64)
            yp_c = np.asarray(q50[c], dtype=np.float64)
            mask = np.isfinite(yt_c) & np.isfinite(yp_c)
            if not mask.any():
                continue
            mae = float(np.mean(np.abs(yt_c[mask] - yp_c[mask])))
            denom = channel_denom(ctx[c], period)
            out.append(min(max(mae / denom, 1e-4), 1e4))
    return np.asarray(out, dtype=np.float64)


def compute_val_mase(ctx_list: list[np.ndarray], y_true_list: list[np.ndarray], q_pred_list: list[np.ndarray], period: int) -> float | None:
    arr = compute_item_mases(ctx_list, y_true_list, q_pred_list, period)
    if arr.size == 0:
        return None
    return math.exp(float(np.mean(np.log(arr))))


def check_safe_log_transform(y: np.ndarray):
    arr = np.asarray(y, dtype=np.float32)
    fin = arr[np.isfinite(arr)]
    if fin.size < 4:
        return None, None
    y_min, y_max = float(np.min(fin)), float(np.max(fin))
    if y_min < 0.0 or y_max <= y_min:
        return None, None
    if float(np.mean(fin <= 1e-9)) >= 0.30:
        return None, None
    y_med = float(np.median(fin))
    if y_med <= 0.0:
        return None, None
    y_mean, y_std = float(np.mean(fin)), float(np.std(fin))
    if not ((y_max / (y_med + 1e-6) > 3.0) or (y_std / (y_mean + 1e-6) > 0.5)):
        return None, None
    m = y_min
    s = max(float(np.median(fin - m)), y_std * 0.1, 1e-6)
    z = np.log1p(np.clip((arr - m) / s, 0.0, None)).astype(np.float32)
    z_fin = z[np.isfinite(arr)]
    if not np.isfinite(z_fin).all():
        return None, None
    return z, (m, s, float(np.max(z_fin)), True, bool(np.all(fin == np.round(fin))))


def check_seasonal_unweighted(y: np.ndarray, period: int, horizon: int, rule: str = ""):
    if period < 2 or rule in COARSE_SEASONAL_RULES:
        return None, None
    arr = np.asarray(y, dtype=np.float32)
    L = arr.shape[-1]
    if L < 5 * period:
        return None, None
    fin_mask = np.isfinite(arr)
    fin = arr[fin_mask]
    if fin.size < 5 * period:
        return None, None
    var_y = float(np.var(fin))
    if var_y <= 1e-12:
        return None, None
    n_cycles = min(12, L // period)
    tail = arr[-(n_cycles * period) :].reshape(n_cycles, period)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s_cycle = np.nanmean(tail, axis=0)
    if not np.isfinite(s_cycle).all():
        s_cycle = np.where(np.isfinite(s_cycle), s_cycle, float(np.mean(fin)))
    past_idx = (np.arange(L) - L) % period
    s_hat_past = s_cycle[past_idx].astype(np.float32)
    res = (arr - s_hat_past).astype(np.float32)
    if 1.0 - float(np.var(res[fin_mask])) / max(var_y, 1e-12) < 0.25:
        return None, None
    s_hat_fut = s_cycle[np.arange(horizon) % period].astype(np.float32)[:, None]
    return res, (s_hat_fut, bool(np.all(fin >= 0.0)), bool(np.all(fin == np.round(fin))))


# ---------------------------------------------------------------------------
# Pure NumPy Statistical & Local Covariance Experts
# ---------------------------------------------------------------------------

def _ridge_solve(X: np.ndarray, y: np.ndarray, alpha: float, penalize_first: bool = False) -> np.ndarray:
    F = X.shape[1]
    reg = np.full(F, float(alpha), dtype=np.float64)
    if not penalize_first and F > 0:
        reg[0] = 0.0
    XtX = X.T @ X + np.diag(reg)
    Xty = X.T @ y
    try:
        w = np.linalg.solve(XtX + 1e-6 * np.eye(F), Xty)
    except np.linalg.LinAlgError:
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.asarray(w, dtype=np.float64)


def forecast_1d_ridge_fourier(raw_1d: np.ndarray, H: int, period: int) -> np.ndarray:
    y = clean_1d_causal(raw_1d, max_len=2048).astype(np.float64)
    L = y.size
    if np.ptp(y) < 1e-8 or L < 6:
        return np.full((H, 9), float(y[-1]), dtype=np.float32)
    p = max(1, int(period))
    y_med = float(np.median(y))
    y_scale = max(float(np.std(y)), abs(y_med) * 1e-4, 1e-6)
    yn = (y - y_med) / y_scale

    K = 3 if (p >= 4 and L >= 2 * p) else 0
    if K > 0:
        h_grid = np.arange(1, K + 1, dtype=np.float64)
        ang_tr = 2.0 * np.pi * (np.arange(L, dtype=np.float64)[:, None] * h_grid[None, :]) / float(p)
        ang_fu = 2.0 * np.pi * (np.arange(L, L + H, dtype=np.float64)[:, None] * h_grid[None, :]) / float(p)
        tr_tr = np.arange(L, dtype=np.float64) / max(float(L), 1.0) - 0.5
        tr_fu = np.arange(L, L + H, dtype=np.float64) / max(float(L), 1.0) - 0.5
        X_tr = np.column_stack([np.ones(L), tr_tr, np.sin(ang_tr), np.cos(ang_tr)])
        X_fu = np.column_stack([np.ones(H), tr_fu, np.sin(ang_fu), np.cos(ang_fu)])
    else:
        tr_tr = np.arange(L, dtype=np.float64) / max(float(L), 1.0) - 0.5
        tr_fu = np.arange(L, L + H, dtype=np.float64) / max(float(L), 1.0) - 0.5
        X_tr = np.column_stack([np.ones(L), tr_tr])
        X_fu = np.column_stack([np.ones(H), tr_fu])

    w_lin = _ridge_solve(X_tr, yn, alpha=1.0)
    lin_tr = X_tr @ w_lin
    lin_fu = X_fu @ w_lin
    res_tr = yn - lin_tr

    lag_cand = [1, 2, 3, 4]
    if p >= 4 and L > p + 8:
        lag_cand.extend([p - 1, p, p + 1])
    if p >= 4 and L > 2 * p + 8:
        lag_cand.append(2 * p)
    lags = sorted({lg for lg in lag_cand if 1 <= lg < L - 6})

    yhat_res = np.zeros(H, dtype=np.float64)
    if lags:
        start_t = max(lags)
        n_ar = L - start_t
        if n_ar >= len(lags) + 6:
            X_ar = np.column_stack([np.ones(n_ar)] + [res_tr[start_t - lg : L - lg] for lg in lags])
            y_ar = res_tr[start_t:]
            w_ar = _ridge_solve(X_ar, y_ar, alpha=max(4.0, 0.02 * n_ar))
            hist = list(res_tr)
            for h_i in range(H):
                nxt = float(w_ar[0] + sum(w_ar[j + 1] * hist[-lg] for j, lg in enumerate(lags)))
                nxt = float(np.clip(nxt, -4.0, 4.0))
                yhat_res[h_i] = nxt
                hist.append(nxt)
            sigma = float(np.std(y_ar - X_ar @ w_ar))
        else:
            sigma = float(np.std(res_tr))
    else:
        sigma = float(np.std(res_tr))

    sigma = max(sigma, 0.05)
    pred_med = y_med + y_scale * (lin_fu + yhat_res)
    spread = y_scale * sigma * np.sqrt(np.arange(1, H + 1, dtype=np.float64) ** 0.65)[:, None] * Z_DECILES[None, :]
    return np.maximum.accumulate((pred_med[:, None] + spread), axis=-1).astype(np.float32)


def forecast_1d_damped_theta(raw_1d: np.ndarray, H: int, period: int) -> np.ndarray:
    y = clean_1d_causal(raw_1d, max_len=2048).astype(np.float64)
    L = y.size
    if np.ptp(y) < 1e-8 or L < 4:
        return np.full((H, 9), float(y[-1]), dtype=np.float32)
    p = max(1, int(period))
    has_seas = (p >= 2) and (L >= 2 * p)

    y_deseas = y.copy()
    s_fut = np.zeros(H, dtype=np.float64)
    if has_seas:
        n_cyc = min(12, L // p)
        tail = y[-(n_cyc * p) :].reshape(n_cyc, p)
        s_cyc = np.mean(tail, axis=0) - float(np.mean(tail))
        past_idx = (np.arange(L) - L) % p
        y_deseas = y - s_cyc[past_idx]
        s_fut = s_cyc[np.arange(H) % p]

    t = np.arange(L, dtype=np.float64)
    tm = float(np.mean(t))
    denom = float(np.sum((t - tm) ** 2))
    slope = float(np.sum((t - tm) * (y_deseas - np.mean(y_deseas))) / max(denom, 1e-8))
    best_a, best_sse = 0.25, float("inf")
    lvl_arr = y_deseas[-min(L, 256) :]
    for a in (0.10, 0.25, 0.45, 0.70):
        lvl = float(lvl_arr[0])
        sse = 0.0
        for v in lvl_arr[1:]:
            sse += (v - lvl) ** 2
            lvl = a * v + (1.0 - a) * lvl
        if sse < best_sse:
            best_sse, best_a = sse, a

    lvl = float(lvl_arr[0])
    resid = []
    for v in lvl_arr[1:]:
        resid.append(v - lvl)
        lvl = best_a * v + (1.0 - best_a) * lvl
    sigma = max(float(np.std(resid)) if len(resid) >= 2 else float(np.std(y_deseas)) * 0.2, 1e-6)

    h_steps = np.arange(1, H + 1, dtype=np.float64)
    phi = 0.90
    damped_cum = np.cumsum(phi ** np.arange(1, H + 1, dtype=np.float64))
    pred_med = lvl + 0.5 * slope * damped_cum + s_fut
    spread = sigma * np.sqrt(1.0 + best_a ** 2 * np.maximum(0.0, h_steps - 1.0))[:, None] * Z_DECILES[None, :]
    return np.maximum.accumulate((pred_med[:, None] + spread), axis=-1).astype(np.float32)


def forecast_1d_local_cov(raw_1d: np.ndarray, H: int, period: int) -> np.ndarray:
    y = clean_1d_causal(raw_1d, max_len=8192).astype(np.float64)
    if y.size < 32 or np.ptp(y) < 1e-8:
        return forecast_1d_damped_theta(y, H, period)
    p = max(1, int(period))
    q = local_cov_conditional(y, H, p)
    return np.maximum.accumulate(q, axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Pooling, S6, & S7 Empirical-Bayes Significance-Gated Stacker
# ---------------------------------------------------------------------------

def _cdfmix_chunk(qs_flat: np.ndarray, w_flat: np.ndarray) -> np.ndarray:
    M, K, Q = qs_flat.shape
    w_norm = w_flat / np.maximum(np.sum(w_flat, axis=1, keepdims=True), 1e-12)
    tau = DECILES
    pad = np.empty((M, K, Q + 2), dtype=np.float64)
    pad[:, :, 1:-1] = qs_flat
    bw = np.maximum(qs_flat[:, :, -1:] - qs_flat[:, :, :1], 1e-6)
    pad[:, :, 0:1] = qs_flat[:, :, :1] - 0.5 * bw
    pad[:, :, -1:] = qs_flat[:, :, -1:] + 0.5 * bw
    k_grid = np.linspace(0.0, 1.0, Q + 2, dtype=np.float64)
    d_knots = pad.reshape(M, K * (Q + 2))
    out = np.empty((M, Q), dtype=np.float64)
    for m in range(M):
        grid = np.unique(d_knots[m])
        if grid.size < 2:
            out[m] = grid[0]
            continue
        cdf = np.zeros(grid.size, dtype=np.float64)
        for k in range(K):
            wk = w_norm[m, k]
            if wk > 0.0:
                cdf += wk * np.interp(grid, pad[m, k], k_grid, left=0.0, right=1.0)
        out[m] = np.interp(tau, cdf, grid, left=grid[0], right=grid[-1])
    return np.maximum.accumulate(out, axis=-1).astype(np.float32)


def pool_task_list_hweights(experts_list: list[list[np.ndarray]], w_hk: np.ndarray, chunk_size: int = 20000) -> list[np.ndarray]:
    N = len(experts_list[0])
    out = [None] * N
    flat_refs = []
    for i in range(N):
        C, H, _ = experts_list[0][i].shape
        for c in range(C):
            flat_refs.append((i, c, H))
    out_arrays = [np.empty_like(experts_list[0][i], dtype=np.float32) for i in range(N)]
    K = len(experts_list)
    for pos in range(0, len(flat_refs), chunk_size):
        batch = flat_refs[pos : pos + chunk_size]
        M = sum(h for _, _, h in batch)
        qs_flat = np.empty((M, K, 9), dtype=np.float64)
        w_flat = np.empty((M, K), dtype=np.float64)
        off = 0
        for i, c, H in batch:
            for k in range(K):
                qs_flat[off : off + H, k, :] = experts_list[k][i][c]
            w_flat[off : off + H, :] = w_hk[:H, :]
            off += H
        res = _cdfmix_chunk(qs_flat, w_flat)
        off = 0
        for i, c, H in batch:
            out_arrays[i][c] = res[off : off + H]
            off += H
    return [enforce_monotonic(a, "S7_cdf") for a in out_arrays]


def pool_task_list_geom_hweights(experts_list: list[list[np.ndarray]], w_hk: np.ndarray, raw_items: list[np.ndarray] | None = None) -> list[np.ndarray]:
    """Log-space geometric quantile mixture on strictly nonnegative series; CDF-mix otherwise."""
    cdf_out = pool_task_list_hweights(experts_list, w_hk)
    if raw_items is None:
        return cdf_out
    K = len(experts_list)
    out = []
    for i, orig in enumerate(raw_items):
        q_cdf = cdf_out[i].copy()
        C, H, _ = q_cdf.shape
        w = w_hk[:H, :] / np.maximum(np.sum(w_hk[:H, :], axis=1, keepdims=True), 1e-12)
        for c in range(C):
            fin = orig[c][np.isfinite(orig[c])]
            if fin.size > 0 and float(np.min(fin)) >= 0.0:
                log_q = np.zeros((H, 9), dtype=np.float64)
                ok = True
                for k in range(K):
                    if np.max(w[:, k]) <= 0.0:
                        continue
                    qk = np.asarray(experts_list[k][i][c], dtype=np.float64)
                    if np.min(qk) < -1e-6:
                        ok = False
                        break
                    log_q += w[:, k : k + 1] * np.log1p(np.maximum(qk, 0.0))
                if ok:
                    # Keep median geometric, blend tails 50/50 CDF+geom for spread calibration
                    qg = np.expm1(np.clip(log_q, 0.0, 20.0))
                    q_cdf[c, :, 4] = qg[:, 4].astype(np.float32)
                    q_cdf[c] = np.maximum.accumulate(q_cdf[c], axis=-1)
        out.append(enforce_monotonic(q_cdf, "geom"))
    return out


def pool_task_list(experts_list: list[list[np.ndarray]], weights: list[float]) -> list[np.ndarray]:
    H = int(experts_list[0][0].shape[1]) if experts_list[0] else 1
    w_hk = np.broadcast_to(np.asarray(weights, dtype=np.float64)[None, :], (H, len(weights))).copy()
    return pool_task_list_hweights(experts_list, w_hk)


def _passes_gate(name: str, val_errs: dict[str, float | None], gates: dict[str, float] | None, ref_key: str) -> bool:
    if not gates or name not in gates:
        return True
    e_ref = val_errs.get(ref_key)
    e_sub = val_errs.get(name)
    if e_ref is None or e_sub is None:
        return False
    return float(e_sub) <= float(gates[name]) * float(e_ref)


def compute_family_router_v3(
    val_errs: dict[str, float | None],
    names: list[str],
    families: dict[str, list[str]],
    n_val: int,
    *,
    beta: float = 20.0,
    guard_mult: float = 1.06,
    gates: dict[str, float] | None = None,
    ref_key: str = "C3_large",
) -> list[float]:
    K = len(names)
    if n_val <= 0 or val_errs.get(names[0]) is None:
        return [1.0] + [0.0] * (K - 1)
    fam_best: dict[str, tuple[str, float]] = {}
    for fam, members in families.items():
        avail = [(m, float(val_errs[m])) for m in members if m in names and val_errs.get(m) is not None and _passes_gate(m, val_errs, gates, ref_key)]
        if avail:
            best_m, best_e = min(avail, key=lambda x: x[1])
            fam_best[fam] = (best_m, best_e)
    if "C3" not in fam_best:
        return [1.0] + [0.0] * (K - 1)
    c3_m, e_c3 = fam_best["C3"]
    eff_guard = 0.96 if n_val < 8 else guard_mult
    surv = [("C3", c3_m, e_c3)]
    non_c3_errs = []
    for fam, (m_name, e_val) in fam_best.items():
        if fam == "C3":
            continue
        non_c3_errs.append(e_val)
        if e_val <= eff_guard * e_c3:
            surv.append((fam, m_name, e_val))
    if len(surv) == 1:
        w = [0.0] * K
        w[names.index(c3_m)] = 1.0
        return w
    min_non_c3 = min(non_c3_errs) if non_c3_errs else e_c3
    alpha_anchor = 1.0 if min_non_c3 < 0.96 * e_c3 else 1.2
    e_star = min(x[2] for x in surv)
    beta_eff = float(beta) * min(1.0, math.sqrt(n_val / 16.0))
    scores = [(alpha_anchor if fam == "C3" else 1.0) * math.exp(-beta_eff * ((e - e_star) / max(e_star, 1e-8))) for fam, _m, e in surv]
    z = sum(scores)
    w = [0.0] * K
    for (_fam, m_name, _e), sc in zip(surv, scores, strict=True):
        w[names.index(m_name)] = sc / z
    return w


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        out = np.zeros_like(v)
        out[int(np.argmax(v))] = 1.0
        return out
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _solve_simplex_logmase_pgd(P: np.ndarray, Y: np.ndarray, mask: np.ndarray, row_inv_d: np.ndarray, anchor_w: np.ndarray, lam_eff: float, n_steps: int = 400) -> np.ndarray:
    M = P.shape[1]
    w = anchor_w.copy()
    best_w = anchor_w.copy()
    best_obj = float("inf")
    eps = 1e-4
    for t in range(n_steps):
        pred = np.tensordot(w, P, axes=(0, 0))
        err = pred - Y
        mase_i = np.sum(np.abs(err) * mask, axis=-1) * row_inv_d
        obj = float(np.mean(np.log(mase_i + eps))) + lam_eff * float(np.sum((w - anchor_w) ** 2))
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_w = w.copy()
        inv_m = (1.0 / (mase_i + eps)) / float(M)
        sgn = np.sign(err) * mask * (row_inv_d * inv_m)[:, None]
        grad = np.sum(P * sgn[None, :, :], axis=(1, 2)) + 2.0 * lam_eff * (w - anchor_w)
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-12:
            break
        eta = 0.08 * (0.5 * (1.0 + math.cos(math.pi * t / float(n_steps)))) + 0.005 / math.sqrt(t + 1.0)
        w = _project_simplex(w - eta * (grad / gnorm))
    best_w = np.where(best_w < 1e-3, 0.0, best_w)
    if float(np.sum(best_w)) <= 0.0:
        return anchor_w.copy()
    return best_w / float(np.sum(best_w))


def _prepare_val_tensors(val_fold: dict, val_experts: list[list[np.ndarray]], keep: list[int]):
    period = int(val_fold["period"])
    P_rows, Y_rows, M_rows, D_rows = [], [], [], []
    for item_i, (ctx, yt) in enumerate(zip(val_fold["ctx"], val_fold["y_true"], strict=True)):
        for c in range(ctx.shape[0]):
            yt_c = np.asarray(yt[c], dtype=np.float64)
            mask_c = np.isfinite(yt_c)
            cnt = int(np.sum(mask_c))
            if cnt == 0:
                continue
            d = channel_denom(ctx[c], period)
            p_k = np.stack([val_experts[k][item_i][c, :, 4].astype(np.float64) for k in keep], axis=0)
            if not np.isfinite(p_k).all():
                continue
            P_rows.append(p_k)
            Y_rows.append(np.where(mask_c, yt_c, 0.0))
            M_rows.append(mask_c.astype(np.float64))
            D_rows.append(1.0 / (d * cnt))
    if not P_rows:
        return None
    return (np.stack(P_rows, axis=1), np.stack(Y_rows, axis=0), np.stack(M_rows, axis=0), np.asarray(D_rows, dtype=np.float64))


def fit_logmase_horizon_binned(
    val_fold: dict,
    val_errs: dict[str, float | None],
    val_experts: list[list[np.ndarray]],
    names: list[str],
    w_anchor_full: list[float],
    H_test: int,
    *,
    lam0: float = 0.004,
    lam_bin: float = 0.008,
    gates: dict[str, float] | None = None,
    ref_key: str = "C3_large",
    stat_names: set[str] | None = None,
    stat_max_mult: float = 1.12,
    keep_ratio: float = 1.50,
    extra_elig_mask: list[bool] | None = None,
) -> tuple[list[float], np.ndarray, list[list[float]]]:
    K = len(names)
    anchor_np = np.asarray(w_anchor_full, dtype=np.float64)
    anchor_np = anchor_np / float(np.sum(anchor_np)) if float(np.sum(anchor_np)) > 0 else np.eye(1, K)[0]
    n_val = int(val_fold["n_val"])
    H_val = int(val_fold["H_val"])
    if n_val <= 0 or val_errs.get(names[0]) is None:
        w_fb = list(anchor_np)
        return w_fb, np.broadcast_to(anchor_np[None, :], (H_test, K)).copy(), [w_fb, w_fb, w_fb]

    s_names = stat_names or set()
    neural_errs = [float(val_errs[n]) for i, n in enumerate(names) if n not in s_names and val_errs.get(n) is not None and _passes_gate(n, val_errs, gates, ref_key) and (extra_elig_mask is None or extra_elig_mask[i])]
    best_neural = min(neural_errs) if neural_errs else float(val_errs[names[0]])
    elig_base = [float(val_errs[n]) for i, n in enumerate(names) if val_errs.get(n) is not None and _passes_gate(n, val_errs, gates, ref_key) and (extra_elig_mask is None or extra_elig_mask[i]) and (n not in s_names or float(val_errs[n]) <= stat_max_mult * best_neural)]
    best_base_err = min(elig_base) if elig_base else float(val_errs[names[0]])
    keep = [
        i for i in range(K)
        if val_errs.get(names[i]) is not None
        and (extra_elig_mask is None or extra_elig_mask[i])
        and _passes_gate(names[i], val_errs, gates, ref_key)
        and (names[i] not in s_names or float(val_errs[names[i]]) <= stat_max_mult * best_neural)
        and float(val_errs[names[i]]) <= keep_ratio * best_base_err
    ]
    if not keep:
        keep = [0]
    if len(keep) == 1:
        w_one = [0.0] * K
        w_one[keep[0]] = 1.0
        return w_one, np.broadcast_to(np.asarray(w_one)[None, :], (H_test, K)).copy(), [w_one, w_one, w_one]

    prep = _prepare_val_tensors(val_fold, val_experts, keep)
    if prep is None:
        w_fb = list(anchor_np)
        return w_fb, np.broadcast_to(anchor_np[None, :], (H_test, K)).copy(), [w_fb, w_fb, w_fb]
    P, Y, mask, row_inv_d = prep
    anc_keep = anchor_np[keep]
    anc_keep = anc_keep / float(np.sum(anc_keep)) if float(np.sum(anc_keep)) > 0.0 else np.ones(len(keep), dtype=np.float64) / float(len(keep))

    lam_eff = float(lam0) / math.sqrt(max(n_val, 1) / 16.0)
    w_glob_keep = _solve_simplex_logmase_pgd(P, Y, mask, row_inv_d, anc_keep, lam_eff)
    w_global = [0.0] * K
    for loc_i, orig_i in enumerate(keep):
        w_global[orig_i] = float(w_glob_keep[loc_i])
    w_hk_fallback = np.broadcast_to(np.asarray(w_global, dtype=np.float64)[None, :], (H_test, K)).copy()
    if H_test < 12 or n_val < 16 or H_val < 6:
        return w_global, w_hk_fallback, [w_global, w_global, w_global]

    lam_b_eff = float(lam_bin) / math.sqrt(max(n_val, 1) / 16.0)
    val_bins = np.array_split(np.arange(H_val), 3)
    bin_ws_full = []
    for idx_b in val_bins:
        Pb, Yb, mb = P[:, :, idx_b], Y[:, idx_b], mask[:, idx_b]
        cnt_b = np.sum(mb, axis=-1)
        valid_r = cnt_b > 0
        if int(np.sum(valid_r)) == 0:
            bin_ws_full.append(list(w_global))
            continue
        row_inv_b = row_inv_d[valid_r] * (np.sum(mask[valid_r], axis=-1) / cnt_b[valid_r])
        wb_keep = _solve_simplex_logmase_pgd(Pb[:, valid_r, :], Yb[valid_r], mb[valid_r], row_inv_b, w_glob_keep, lam_b_eff)
        w_full = [0.0] * K
        for loc_i, orig_i in enumerate(keep):
            w_full[orig_i] = float(wb_keep[loc_i])
        bin_ws_full.append(w_full)

    test_bins = np.array_split(np.arange(H_test), 3)
    w_hk = np.empty((H_test, K), dtype=np.float64)
    for b_i, idx_t in enumerate(test_bins):
        w_hk[idx_t] = np.asarray(bin_ws_full[b_i], dtype=np.float64)[None, :]
    for b_left in (0, 1):
        if len(test_bins[b_left]) > 0 and len(test_bins[b_left + 1]) > 0:
            bnd = int(test_bins[b_left][-1])
            wl, wr = np.asarray(bin_ws_full[b_left], dtype=np.float64), np.asarray(bin_ws_full[b_left + 1], dtype=np.float64)
            if bnd >= 0 and bnd + 1 < H_test:
                w_hk[bnd] = 0.75 * wl + 0.25 * wr
                w_hk[bnd + 1] = 0.25 * wl + 0.75 * wr
    w_hk = w_hk / np.maximum(np.sum(w_hk, axis=1, keepdims=True), 1e-12)
    return w_global, w_hk, bin_ws_full


def fit_s7_eb(
    val_fold: dict,
    verrs: dict[str, float | None],
    sub_vlists: list[list[np.ndarray]],
    keep_names: list[str],
    fam_map: dict[str, list[str]],
    H_test: int,
    *,
    ref_key: str,
    sub_gates: dict[str, float] | None = None,
    stat_names: set[str] | None = None,
    stat_max_mult: float = 0.92,
    strict_view_names: set[str] | None = None,
    has_known_cov: bool = False,
    cov_blind_names: set[str] | None = None,
    cov_aware_names: set[str] | None = None,
    allow_low_n_val: bool = False,
) -> tuple[list[float], np.ndarray, list[list[float]], dict]:
    """S7: Item-level paired significance gating + Empirical-Bayes anchor shrinkage."""
    K = len(keep_names)
    ref_idx = keep_names.index(ref_key)
    e_ref_arr = np.zeros(K)
    e_ref_arr[ref_idx] = 1.0
    n_val = int(val_fold["n_val"])
    period = int(val_fold["period"])

    if n_val <= 0 or (n_val < 4 and not allow_low_n_val) or verrs.get(ref_key) is None:
        w0 = list(e_ref_arr)
        return w0, np.broadcast_to(e_ref_arr[None, :], (H_test, K)).copy(), [w0, w0, w0], {"alpha_eb": 0.0, "t_ens": 0.0}

    ref_items = compute_item_mases(val_fold["ctx"], val_fold["y_true"], sub_vlists[ref_idx], period)
    if ref_items.size == 0:
        w0 = list(e_ref_arr)
        return w0, np.broadcast_to(e_ref_arr[None, :], (H_test, K)).copy(), [w0, w0, w0], {"alpha_eb": 0.0, "t_ens": 0.0}
    log_ref = np.log(ref_items + 1e-4)

    s_names = stat_names or set()
    sv_names = strict_view_names or set()
    cb_names = cov_blind_names or set()
    ca_names = cov_aware_names or {ref_key}

    best_cov_err = min(
        [float(verrs[n]) for n in ca_names if n in keep_names and verrs.get(n) is not None],
        default=float(verrs[ref_key]),
    )

    elig = [True] * K
    item_logs = {}
    for idx_k, name in enumerate(keep_names):
        if idx_k == ref_idx:
            item_logs[idx_k] = log_ref
            continue
        ve = verrs.get(name)
        if ve is None or not sub_vlists[idx_k]:
            elig[idx_k] = False
            continue
        k_items = compute_item_mases(val_fold["ctx"], val_fold["y_true"], sub_vlists[idx_k], period)
        if k_items.size != ref_items.size:
            elig[idx_k] = False
            continue
        lk = np.log(k_items + 1e-4)
        item_logs[idx_k] = lk
        diff = log_ref - lk
        se = float(np.std(diff)) / max(math.sqrt(diff.size), 1.0)
        t_k = float(np.mean(diff)) / max(se, 1e-6)
        win_k = float(np.mean(diff > 0.0))

        if name in s_names:
            if n_val < 16 or ve > stat_max_mult * float(verrs[ref_key]) or t_k < 1.5 or win_k < 0.55:
                elig[idx_k] = False
        elif sub_gates and name in sub_gates:
            if n_val < 16 or ve > float(sub_gates[name]) * float(verrs[ref_key]) or t_k < 1.5:
                elig[idx_k] = False
        elif name in sv_names:
            if n_val < 4 or ve > 0.995 * float(verrs[ref_key]) or t_k < 0.8:
                elig[idx_k] = False
        elif has_known_cov and name in cb_names:
            if n_val < 8 or ve > 0.94 * best_cov_err or t_k < 2.0:
                elig[idx_k] = False

    verrs_f = {n: (verrs[n] if elig[i] else None) for i, n in enumerate(keep_names)}
    w_r3 = compute_family_router_v3(
        verrs_f, keep_names, fam_map, n_val,
        beta=20.0, guard_mult=1.00, gates=sub_gates, ref_key=ref_key,
    )
    w_glob, w_hk, bins = fit_logmase_horizon_binned(
        val_fold, verrs_f, sub_vlists, keep_names, w_r3, H_test,
        lam0=0.008, lam_bin=0.012, gates=sub_gates, ref_key=ref_key,
        stat_names=s_names, stat_max_mult=stat_max_mult, keep_ratio=1.25,
        extra_elig_mask=elig,
    )

    # Empirical-Bayes anchor shrinkage using paired t-stat of ensemble vs C3 anchor
    val_ens = pool_task_list(sub_vlists, w_glob)
    ens_items = compute_item_mases(val_fold["ctx"], val_fold["y_true"], val_ens, period)
    d_ens = log_ref - np.log(ens_items + 1e-4)
    se_ens = float(np.std(d_ens)) / max(math.sqrt(d_ens.size), 1.0)
    t_ens = float(np.mean(d_ens)) / max(se_ens, 1e-6)

    if n_val < 4 or t_ens <= 0.5:
        alpha_eb = 0.0
    else:
        shrink_t = max(0.0, 1.0 - (0.75 / max(t_ens, 1e-6)) ** 2)
        alpha_eb = float(np.clip(shrink_t * (n_val / (n_val + 4.0)), 0.0, 1.0))

    w_glob_eb = [float((1.0 - alpha_eb) * e_ref_arr[i] + alpha_eb * w_glob[i]) for i in range(K)]
    w_hk_eb = (1.0 - alpha_eb) * e_ref_arr[None, :] + alpha_eb * w_hk
    bins_eb = [[float((1.0 - alpha_eb) * e_ref_arr[i] + alpha_eb * b[i]) for i in range(K)] for b in bins]
    return w_glob_eb, w_hk_eb, bins_eb, {"alpha_eb": round(alpha_eb, 3), "t_ens": round(t_ens, 2), "n_elig": sum(elig)}


def fit_s7_eb_v2(
    val_fold: dict,
    verrs: dict[str, float | None],
    sub_vlists: list[list[np.ndarray]],
    keep_names: list[str],
    fam_map: dict[str, list[str]],
    H_test: int,
    *,
    ref_key: str,
    sub_gates: dict[str, float] | None = None,
    stat_names: set[str] | None = None,
    stat_max_mult: float = 0.92,
    strict_view_names: set[str] | None = None,
    has_known_cov: bool = False,
    cov_blind_names: set[str] | None = None,
    cov_aware_names: set[str] | None = None,
    allow_low_n_val: bool = False,
    min_n_eff: int = 6,
    t_ens_min: float = 1.5,
    eb_scale: float = 0.75,
    sub_t_min: float = 2.0,
    use_n_items_orig: bool = True,
) -> tuple[list[float], np.ndarray, list[list[float]], dict]:
    """S7-v2: Effective-DOF cluster-aware significance gating + configurable EB anchor shrinkage."""
    K = len(keep_names)
    ref_idx = keep_names.index(ref_key)
    e_ref_arr = np.zeros(K)
    e_ref_arr[ref_idx] = 1.0
    n_val = int(val_fold["n_val"])
    n_eff = min(n_val, int(val_fold.get("n_items_orig", n_val))) if use_n_items_orig else n_val
    period = int(val_fold["period"])

    if n_val <= 0 or (n_eff < min_n_eff and not allow_low_n_val) or verrs.get(ref_key) is None:
        w0 = list(e_ref_arr)
        return w0, np.broadcast_to(e_ref_arr[None, :], (H_test, K)).copy(), [w0, w0, w0], {"alpha_eb": 0.0, "t_ens": 0.0, "n_eff": n_eff}

    ref_items = compute_item_mases(val_fold["ctx"], val_fold["y_true"], sub_vlists[ref_idx], period)
    if ref_items.size == 0:
        w0 = list(e_ref_arr)
        return w0, np.broadcast_to(e_ref_arr[None, :], (H_test, K)).copy(), [w0, w0, w0], {"alpha_eb": 0.0, "t_ens": 0.0, "n_eff": n_eff}
    log_ref = np.log(ref_items + 1e-4)

    s_names = stat_names or set()
    sv_names = strict_view_names or set()
    cb_names = cov_blind_names or set()
    ca_names = cov_aware_names or {ref_key}

    best_cov_err = min(
        [float(verrs[n]) for n in ca_names if n in keep_names and verrs.get(n) is not None],
        default=float(verrs[ref_key]),
    )
    dof_mult = math.sqrt(max(n_val, 1) / max(n_eff, 1)) if (use_n_items_orig and n_val > n_eff) else 1.0

    elig = [True] * K
    for idx_k, name in enumerate(keep_names):
        if idx_k == ref_idx:
            continue
        ve = verrs.get(name)
        if ve is None or not sub_vlists[idx_k]:
            elig[idx_k] = False
            continue
        k_items = compute_item_mases(val_fold["ctx"], val_fold["y_true"], sub_vlists[idx_k], period)
        if k_items.size != ref_items.size:
            elig[idx_k] = False
            continue
        lk = np.log(k_items + 1e-4)
        diff = log_ref - lk
        se = (float(np.std(diff)) / max(math.sqrt(diff.size), 1.0)) * dof_mult
        t_k = float(np.mean(diff)) / max(se, 1e-6)
        win_k = float(np.mean(diff > 0.0))

        if name in s_names:
            if n_eff < 16 or ve > stat_max_mult * float(verrs[ref_key]) or t_k < max(1.5, sub_t_min - 0.5) or win_k < 0.55:
                elig[idx_k] = False
        elif sub_gates and name in sub_gates:
            if n_eff < 16 or ve > float(sub_gates[name]) * float(verrs[ref_key]) or t_k < sub_t_min:
                elig[idx_k] = False
        elif name in sv_names:
            if n_eff < 4 or ve > 0.995 * float(verrs[ref_key]) or t_k < 0.8:
                elig[idx_k] = False
        elif has_known_cov and name in cb_names:
            if n_eff < 8 or ve > 0.94 * best_cov_err or t_k < sub_t_min:
                elig[idx_k] = False

    verrs_f = {n: (verrs[n] if elig[i] else None) for i, n in enumerate(keep_names)}
    w_r3 = compute_family_router_v3(
        verrs_f, keep_names, fam_map, max(n_eff, 1),
        beta=20.0, guard_mult=1.00, gates=sub_gates, ref_key=ref_key,
    )
    w_glob, w_hk, bins = fit_logmase_horizon_binned(
        val_fold, verrs_f, sub_vlists, keep_names, w_r3, H_test,
        lam0=0.008, lam_bin=0.012, gates=sub_gates, ref_key=ref_key,
        stat_names=s_names, stat_max_mult=stat_max_mult, keep_ratio=1.25,
        extra_elig_mask=elig,
    )

    val_ens = pool_task_list(sub_vlists, w_glob)
    ens_items = compute_item_mases(val_fold["ctx"], val_fold["y_true"], val_ens, period)
    d_ens = log_ref - np.log(ens_items + 1e-4)
    se_ens = (float(np.std(d_ens)) / max(math.sqrt(d_ens.size), 1.0)) * dof_mult
    t_ens = float(np.mean(d_ens)) / max(se_ens, 1e-6)

    if n_eff < min_n_eff or t_ens <= t_ens_min:
        alpha_eb = 0.0
    else:
        shrink_t = max(0.0, 1.0 - (eb_scale / max(t_ens, 1e-6)) ** 2)
        alpha_eb = float(np.clip(shrink_t * (n_eff / (n_eff + 4.0)), 0.0, 1.0))

    w_glob_eb = [float((1.0 - alpha_eb) * e_ref_arr[i] + alpha_eb * w_glob[i]) for i in range(K)]
    w_hk_eb = (1.0 - alpha_eb) * e_ref_arr[None, :] + alpha_eb * w_hk
    bins_eb = [[float((1.0 - alpha_eb) * e_ref_arr[i] + alpha_eb * b[i]) for i in range(K)] for b in bins]
    return w_glob_eb, w_hk_eb, bins_eb, {"alpha_eb": round(alpha_eb, 3), "t_ens": round(t_ens, 2), "n_elig": sum(elig), "n_eff": n_eff}


def apply_oof_ridge_res(
    test_ens: list[np.ndarray],
    test_c3: list[np.ndarray],
    test_localcov: list[np.ndarray] | None,
    raw_items: list[np.ndarray],
    val_fold: dict,
    val_ens: list[np.ndarray],
    val_c3: list[np.ndarray],
    val_localcov: list[np.ndarray] | None,
) -> tuple[list[np.ndarray], dict]:
    """Strictly causal 3-fold OOF-CV Ridge residual correction around ens/C3 median."""
    n_val = int(val_fold["n_val"])
    if n_val < 36:
        return test_ens, {"active": False, "reason": "low_n_val"}
    period = int(val_fold["period"])

    def _build_rows(ctx_l, ens_l, c3_l, lc_l, y_l=None):
        X_all, y_all, grp_all, scale_all = [], [], [], []
        for ii, (ctx, q_ens, q_c3) in enumerate(zip(ctx_l, ens_l, c3_l, strict=True)):
            C, H, _ = q_ens.shape
            for c in range(C):
                d = channel_denom(ctx[c], period)
                em = q_ens[c, :, 4].astype(np.float64)
                cm = q_c3[c, :, 4].astype(np.float64)
                iqr = np.maximum(q_ens[c, :, 7] - q_ens[c, :, 1], d * 0.05).astype(np.float64)
                fin_c = ctx[c][np.isfinite(ctx[c])]
                last_v = float(fin_c[-1]) if fin_c.size > 0 else float(em[0])
                lcm = lc_l[ii][c, :, 4].astype(np.float64) if lc_l is not None else em
                h_frac = np.arange(1, H + 1, dtype=np.float64) / float(max(H, 1))
                # Normalized residual features
                f1 = np.ones(H, dtype=np.float64)
                f2 = np.clip((em - cm) / d, -2.0, 2.0)
                f3 = np.clip((lcm - em) / d, -2.0, 2.0)
                f4 = np.clip((em - last_v) / d, -4.0, 4.0)
                f5 = np.clip(iqr / d, 0.0, 4.0)
                f6 = h_frac - 0.5
                Xi = np.column_stack([f1, f2, f3, f4, f5, f6])
                X_all.append((ii, c, Xi))
                scale_all.append(d)
                if y_l is not None:
                    yt_c = np.asarray(y_l[ii][c], dtype=np.float64)
                    mask = np.isfinite(yt_c)
                    tgt = np.where(mask, (yt_c - em) / d, 0.0)
                    y_all.append((tgt, mask))
                    grp_all.append(ii)
        return X_all, y_all, grp_all, scale_all

    X_val_items, y_val_items, grp_val, _ = _build_rows(val_fold["ctx"], val_ens, val_c3, val_localcov, val_fold["y_true"])
    if len(X_val_items) < 36:
        return test_ens, {"active": False, "reason": "few_rows"}

    uniq_items = sorted(set(grp_val))
    folds = [set(uniq_items[k::3]) for k in range(3)]
    base_losses, oof_losses = [], []
    best_alpha = 500.0
    alphas = (200.0, 1000.0, 4000.0)

    best_t, best_a = -1e9, 1000.0
    for alpha in alphas:
        b_l, o_l = [], []
        for f_set in folds:
            X_tr, y_tr = [], []
            for (ii, _c, Xi), (yi, mi) in zip(X_val_items, y_val_items, strict=True):
                if ii not in f_set and mi.any():
                    X_tr.append(Xi[mi])
                    y_tr.append(np.clip(yi[mi], -3.0, 3.0))
            if not X_tr:
                continue
            Xt = np.vstack(X_tr)
            yt = np.concatenate(y_tr)
            w = _ridge_solve(Xt, yt, alpha=alpha * max(1.0, len(yt) / 500.0), penalize_first=True)
            for (ii, _c, Xi), (yi, mi) in zip(X_val_items, y_val_items, strict=True):
                if ii in f_set and mi.any():
                    pred_corr = np.clip(Xi[mi] @ w, -0.35, 0.35)
                    b_l.append(math.log(max(float(np.mean(np.abs(yi[mi]))), 1e-4) + 1e-4))
                    o_l.append(math.log(max(float(np.mean(np.abs(yi[mi] - pred_corr))), 1e-4) + 1e-4))
        if len(b_l) >= 24:
            d_l = np.asarray(b_l) - np.asarray(o_l)
            t_v = float(np.mean(d_l)) / max(float(np.std(d_l)) / math.sqrt(len(d_l)), 1e-6)
            if t_v > best_t:
                best_t, best_a = t_v, alpha

    if best_t < 2.5:
        return test_ens, {"active": False, "oof_t": round(best_t, 2)}

    # Refit on all val items with best_a
    X_all = np.vstack([Xi[mi] for (_, _, Xi), (_, mi) in zip(X_val_items, y_val_items) if mi.any()])
    y_all = np.concatenate([np.clip(yi[mi], -3.0, 3.0) for (_, _, _), (yi, mi) in zip(X_val_items, y_val_items) if mi.any()])
    w_fin = _ridge_solve(X_all, y_all, alpha=best_a * max(1.0, len(y_all) / 500.0), penalize_first=True)

    X_test_items, _, _, scales_t = _build_rows(raw_items, test_ens, test_c3, test_localcov, None)
    out = [q.copy() for q in test_ens]
    for (ii, c, Xi), d in zip(X_test_items, scales_t, strict=True):
        delta = np.clip(Xi @ w_fin, -0.25, 0.25) * d
        out[ii][c] = out[ii][c] + delta[:, None].astype(np.float32)
    out_clean = [apply_domain_postproc(q, orig, snap_int=False) for q, orig in zip(out, raw_items, strict=True)]
    return out_clean, {"active": True, "oof_t": round(best_t, 2), "alpha": best_a}


def fit_s7_clustered(
    val_fold: dict,
    sub_vlists: list[list[np.ndarray]],
    sub_tlists: list[list[np.ndarray]],
    raw_items: list[np.ndarray],
    keep_names: list[str],
    fam_map: dict[str, list[str]],
    H_test: int,
    *,
    ref_key: str,
    global_t_preds: list[np.ndarray],
    global_v_preds: list[np.ndarray],
    sub_gates: dict[str, float] | None = None,
    stat_names: set[str] | None = None,
    stat_max_mult: float = 1.0,
) -> tuple[list[np.ndarray], dict]:
    """K=2 median volatility-clustered S7 when n_val >= 64 and OOF CV confirms improvement."""
    n_val = int(val_fold["n_val"])
    if n_val < 64:
        return global_t_preds, {"clustered": False}
    period = int(val_fold["period"])
    val_denoms = np.asarray([np.mean([channel_denom(ctx[c], period) for c in range(ctx.shape[0])]) for ctx in val_fold["ctx"]], dtype=np.float64)
    med_d = float(np.median(val_denoms))
    low_idx = [i for i, dv in enumerate(val_denoms) if dv <= med_d]
    high_idx = [i for i, dv in enumerate(val_denoms) if dv > med_d]
    if len(low_idx) < 24 or len(high_idx) < 24:
        return global_t_preds, {"clustered": False}

    def _subset_vf(idxs):
        return {
            **val_fold,
            "n_val": len(idxs),
            "ctx": [val_fold["ctx"][i] for i in idxs],
            "y_true": [val_fold["y_true"][i] for i in idxs],
        }

    w_hk_by_cl = []
    gain_t_all = []
    for cl_idx in (low_idx, high_idx):
        vf_cl = _subset_vf(cl_idx)
        sv_cl = [[v[i] for i in cl_idx] for v in sub_vlists]
        verrs_cl = {n: compute_val_mase(vf_cl["ctx"], vf_cl["y_true"], sv_cl[k], period) for k, n in enumerate(keep_names)}
        wg_cl, whk_cl, _, info_cl = fit_s7_eb(
            vf_cl, verrs_cl, sv_cl, keep_names, fam_map, H_test,
            ref_key=ref_key, sub_gates=sub_gates, stat_names=stat_names, stat_max_mult=stat_max_mult,
        )
        w_hk_by_cl.append((wg_cl, whk_cl))
        # Compare cluster fit vs global fit on val cluster (rough check with shrinkage gate)
        cl_val_p = pool_task_list(sv_cl, wg_cl)
        gl_val_p = [global_v_preds[i] for i in cl_idx]
        e_cl = np.log(compute_item_mases(vf_cl["ctx"], vf_cl["y_true"], cl_val_p, period) + 1e-4)
        e_gl = np.log(compute_item_mases(vf_cl["ctx"], vf_cl["y_true"], gl_val_p, period) + 1e-4)
        d = e_gl - e_cl
        gain_t_all.append(float(np.mean(d)) / max(float(np.std(d)) / math.sqrt(len(d)), 1e-6))

    if min(gain_t_all) < 1.5:
        return global_t_preds, {"clustered": False, "t_cl": [round(x, 2) for x in gain_t_all]}

    # Blend 50% cluster-specific + 50% global weights for stability
    test_denoms = np.asarray([np.mean([channel_denom(orig[c], period) for c in range(orig.shape[0])]) for orig in raw_items], dtype=np.float64)
    low_mask = test_denoms <= med_d
    p_low = pool_task_list_hweights(sub_tlists, w_hk_by_cl[0][1])
    p_high = pool_task_list_hweights(sub_tlists, w_hk_by_cl[1][1])
    out = [
        enforce_monotonic(0.5 * global_t_preds[i] + 0.5 * (p_low[i] if low_mask[i] else p_high[i]), "S7_cl")
        for i in range(len(raw_items))
    ]
    return out, {"clustered": True, "t_cl": [round(x, 2) for x in gain_t_all]}


# ---------------------------------------------------------------------------
# Shared Inference Adapters for PTFM-r1, TiRex-2, LocalCov, Chronos-2, T0, FS, FM25, TT2
# ---------------------------------------------------------------------------

def make_local_cov_fn(fb_stats: defaultdict):
    def predict_fn(arr2d_list, H, fallback_q0, period=0):
        out = []
        for i, arr2d in enumerate(arr2d_list):
            if not np.isfinite(arr2d).any():
                out.append(fallback_q0[i].copy())
                continue
            q_c = []
            ok = True
            for c in range(arr2d.shape[0]):
                y1 = clean_1d_causal(arr2d[c], max_len=8192)
                if y1.size < 32:
                    ok = False
                    break
                qc = forecast_1d_local_cov(y1, H, period)
                if qc.shape != (H, 9) or not np.isfinite(qc).all():
                    ok = False
                    break
                q_c.append(qc)
            if not ok:
                fb_stats["localcov_fb"] += 1
                out.append(fallback_q0[i].copy())
            else:
                out.append(apply_domain_postproc(np.stack(q_c, axis=0), arr2d, snap_int=True))
        return out
    return predict_fn


def build_ptfm_r1_predictor(fb_stats: defaultdict):
    from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction

    t0 = time.perf_counter()
    model = PatchTSTFMForPrediction.from_pretrained("ibm-granite/granite-timeseries-patchtst-fm-r1").to("cuda").eval()
    max_total = int(getattr(model.config, "context_length", 8192))
    # Smoke test on multiple lengths & H
    with torch.inference_mode():
        xt = torch.randn((2, 128, 1), device="cuda", dtype=torch.float32)
        out_s = model(past_values=xt, prediction_length=24, quantile_levels=list(DECILES))
    q_s = out_s.quantile_outputs
    assert q_s.shape == (2, 9, 24, 1) and torch.isfinite(q_s).all(), f"Unexpected PTFM shape {q_s.shape}"
    print(f"  SMOKE_PTFM_r1_OK ({time.perf_counter() - t0:.2f}s)", flush=True)

    def predict_fn(arr2d_list, H, fallback_q0, _period=0):
        N = len(arr2d_list)
        out = [None] * N
        if H >= max_total - 32:
            fb_stats["ptfm_h_too_long"] += N
            return [q.copy() for q in fallback_q0]
        max_ctx = max(32, max_total - int(H))
        flat = []
        valid_mask = [True] * N
        for i, arr2d in enumerate(arr2d_list):
            if not np.isfinite(arr2d).any():
                valid_mask[i] = False
                out[i] = fallback_q0[i].copy()
                continue
            for c in range(arr2d.shape[0]):
                a1 = clean_1d_causal(arr2d[c], max_len=max_ctx)
                flat.append((i, c, a1))

        by_L = defaultdict(list)
        for item in flat:
            by_L[item[2].shape[-1]].append(item)

        ch_preds = {}
        for L_cur, grp in by_L.items():
            cur_bs = 32 if L_cur <= 2048 else (16 if L_cur <= 4096 else 8)
            pos = 0
            while pos < len(grp):
                chunk = grp[pos : pos + cur_bs]
                xt = torch.from_numpy(np.stack([x for _, _, x in chunk], axis=0)[:, :, None]).to("cuda", dtype=torch.float32)
                try:
                    with torch.inference_mode():
                        fc = model(past_values=xt, prediction_length=int(H), quantile_levels=list(DECILES))
                    qt = fc.quantile_outputs.squeeze(-1).permute(0, 2, 1).detach().float().cpu().numpy()
                    for b, (orig_i, c, _) in enumerate(chunk):
                        ch_preds[(orig_i, c)] = qt[b]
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
                fb_stats["ptfm_nan_fb"] += 1
                out[i] = fallback_q0[i].copy()
            else:
                out[i] = apply_domain_postproc(q_stack, arr2d, snap_int=True)
        return out

    return model, predict_fn


def build_tirex2_predictor(model_id: str, fb_stats: defaultdict):
    from tirex2 import TimeseriesType, load_model

    t0 = time.perf_counter()
    model = load_model(model_id, device="cuda")
    model.model.to("cuda")
    q_lvls = [round(float(x), 4) for x in model._quantile_levels()]
    assert q_lvls == [round(float(x), 4) for x in DECILES], f"Unexpected TiRex2 quantiles: {q_lvls}"
    ts_test = [TimeseriesType(target=torch.randn((2, 128), device="cuda", dtype=torch.float32), past_covariates=None, future_covariates=None)]
    q_chk = model.forecast(ts_test, prediction_length=16, output_type="numpy")
    assert q_chk[0].shape == (2, 9, 16) and np.isfinite(q_chk[0]).all(), f"Unexpected TiRex2 shape {q_chk[0].shape}"
    print(f"  SMOKE_TX2_OK ({model_id}, {time.perf_counter() - t0:.2f}s)", flush=True)

    MAX_CTX = 8192
    MAX_C = 32

    def _run_group(items: list[tuple[int, np.ndarray]], C_cur: int, H: int) -> dict[int, np.ndarray]:
        max_L = max((a.shape[-1] for _, a in items), default=64)
        cur_bs = 32 if (C_cur == 1 and max_L <= 2048) else (8 if C_cur <= 8 else 4)
        preds_map = {}
        pos = 0
        while pos < len(items):
            chunk = items[pos : pos + cur_bs]
            ts_list = [TimeseriesType(target=torch.from_numpy(a), past_covariates=None, future_covariates=None) for _, a in chunk]
            try:
                fcs = model.forecast(ts_list, prediction_length=int(H), output_type="numpy", batch_size=len(chunk))
                for (orig_i, _), fc in zip(chunk, fcs, strict=True):
                    preds_map[orig_i] = np.transpose(np.asarray(fc, dtype=np.float32), (0, 2, 1))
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
                a_clean = np.where(np.isinf(arr2d[:, -MAX_CTX:]), np.nan, arr2d[:, -MAX_CTX:]).astype(np.float32, copy=True)
                for c in range(a_clean.shape[0]):
                    if not np.isfinite(a_clean[c]).any():
                        a_clean[c] = 0.0
                if a_clean.shape[-1] < 4:
                    a_clean = np.pad(a_clean, ((0, 0), (4 - a_clean.shape[-1], 0)), mode="edge")
                by_c[int(a_clean.shape[0])].append((i, a_clean))

        for C, items in by_c.items():
            if C <= MAX_C:
                preds_map = _run_group(items, C, H)
            else:
                preds_map = {orig_i: [] for orig_i, _ in items}
                for s in range(0, C, MAX_C):
                    e = min(C, s + MAX_C)
                    sub_map = _run_group([(orig_i, a[s:e]) for orig_i, a in items], e - s, H)
                    for orig_i, _ in items:
                        preds_map[orig_i].append(sub_map[orig_i])
                preds_map = {orig_i: np.concatenate(parts, axis=0) for orig_i, parts in preds_map.items()}
            for orig_i, _ in items:
                q_arr = preds_map[orig_i]
                if q_arr.shape != (C, H, 9) or not np.isfinite(q_arr).all():
                    fb_stats["tx2_nan_fb"] += 1
                    out[orig_i] = fallback_q0[orig_i].copy()
                else:
                    out[orig_i] = apply_domain_postproc(q_arr, arr2d_list[orig_i], snap_int=True)
        return out

    return model, predict_fn


def build_aion106_predictor(
    zip_or_dir_path: str | Path,
    device: str = "cuda",
    fb_stats: defaultdict | None = None,
    batch_size: int = 64,
    extract_dir: str | Path = "/scratch/aion106",
    apply_postproc: bool = False,
):
    """Load standalone AION-Phase-106-Independent (24.8M, zero Chronos) and wrap to return (C, H, 9) float32."""
    import sys
    import zipfile

    src = Path(zip_or_dir_path)
    if src.is_file() and src.suffix == ".zip":
        dst = Path(extract_dir)
        marker = dst / "phase106.py"
        if not marker.exists():
            dst.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(dst)
        pkg_dir = dst
    elif src.is_dir():
        pkg_dir = src
    else:
        raise FileNotFoundError(f"Aion106 artifact not found: {src}")

    if str(pkg_dir) not in sys.path:
        sys.path.insert(0, str(pkg_dir))
    from phase106 import Aion106

    model = Aion106(device)
    if fb_stats is None:
        fb_stats = defaultdict(int)

    MAX_CTX = 2048
    MAX_STEP_H = 720

    def _predict_rows_single_len(rows_2d: np.ndarray, H: int, period_eff: int) -> np.ndarray:
        """rows_2d: (B, L) float32, each row has >= 1 finite value. Returns (B, H, 9) float32."""
        B = rows_2d.shape[0]
        cur = rows_2d[:, -MAX_CTX:].astype(np.float32, copy=True)
        out_chunks: list[np.ndarray] = []
        rem = int(H)
        while rem > 0:
            step_h = min(rem, MAX_STEP_H)
            preds_b: list[np.ndarray] = []
            for start in range(0, B, batch_size):
                end = min(start + batch_size, B)
                chunk = cur[start:end]
                q_t = model.predict(chunk, horizon=step_h, period=period_eff)
                q_np = q_t.detach().cpu().numpy().astype(np.float32)  # (b, 9, step_h)
                if q_np.ndim == 2:
                    q_np = q_np[None, :, :]
                preds_b.append(q_np)
            q_step = np.concatenate(preds_b, axis=0)  # (B, 9, step_h)
            q_bh9 = np.transpose(q_step, (0, 2, 1))  # (B, step_h, 9)
            out_chunks.append(q_bh9)
            rem -= step_h
            if rem > 0:
                med = q_step[:, 4, :]  # (B, step_h)
                cur = np.concatenate([cur, med], axis=1)[:, -MAX_CTX:].astype(np.float32, copy=False)
        return np.concatenate(out_chunks, axis=1)  # (B, H, 9)

    def predict_fn(
        arr2d_list: list[np.ndarray],
        H: int,
        fallback_q0: list[np.ndarray] | None,
        period: int,
    ) -> list[np.ndarray]:
        period_eff = max(1, int(period)) if period is not None else 1
        H_int = int(H)
        N = len(arr2d_list)
        out: list[np.ndarray | None] = [None] * N
        by_len: dict[int, list[tuple[int, int, np.ndarray]]] = defaultdict(list)

        for i, arr in enumerate(arr2d_list):
            a = np.atleast_2d(np.asarray(arr, dtype=np.float32))
            C = a.shape[0]
            out[i] = np.zeros((C, H_int, 9), dtype=np.float32)
            for c in range(C):
                row = a[c, -MAX_CTX:]
                if row.size == 0 or not np.isfinite(row).any():
                    fb_stats["aion106_allnan_fb"] += 1
                    if fallback_q0 is not None and i < len(fallback_q0):
                        out[i][c] = fallback_q0[i][c]
                    continue
                row_clean = np.where(np.isinf(row), np.nan, row).astype(np.float32, copy=False)
                by_len[int(row_clean.shape[0])].append((i, c, row_clean))

        for L, entries in by_len.items():
            mat = np.stack([e[2] for e in entries], axis=0)  # (M, L)
            try:
                q_all = _predict_rows_single_len(mat, H_int, period_eff)
            except Exception:
                fb_stats["aion106_batch_fallback"] += len(entries)
                q_list = []
                for _, _, r in entries:
                    try:
                        q_list.append(_predict_rows_single_len(r[None, :], H_int, period_eff)[0])
                    except Exception:
                        fb_stats["aion106_row_err_fb"] += 1
                        q_list.append(np.full((H_int, 9), np.nan, dtype=np.float32))
                q_all = np.stack(q_list, axis=0)

            for idx_m, (i, c, _r) in enumerate(entries):
                qi = q_all[idx_m]
                if qi.shape != (H_int, 9) or not np.isfinite(qi).all():
                    fb_stats["aion106_nan_fb"] += 1
                    if fallback_q0 is not None and i < len(fallback_q0):
                        out[i][c] = fallback_q0[i][c]
                    else:
                        out[i][c] = 0.0
                else:
                    out[i][c] = qi

        final: list[np.ndarray] = []
        for i in range(N):
            arr_raw = np.atleast_2d(np.asarray(arr2d_list[i], dtype=np.float32))
            if apply_postproc:
                final.append(apply_domain_postproc(out[i], arr_raw, snap_int=True))
            else:
                final.append(enforce_monotonic(out[i], "aion106"))
        return final

    return model, predict_fn


def fit_s7_online_rolling(
    val_fold_0: dict,
    val_preds_0: dict[str, list[np.ndarray]],
    rolling_histories: list[list[np.ndarray]],
    orig_lens: list[list[int]],
    rolling_preds: dict[str, list[np.ndarray]],
    keep_names: list[str],
    fam_map: dict[str, list[str]],
    H_test: int,
    *,
    ref_key: str,
    n_series: int,
    n_windows: int,
    fit_kwargs: dict | None = None,
    causal_targets_by_w: dict[int, dict[tuple[int, int], np.ndarray]] | None = None,
    max_online_items: int = 256,
    max_refits: int = 12,
    history_tail_max: int | None = None,
    min_target_std: float = 0.0,
) -> tuple[list[np.ndarray], list[dict]]:
    """Strictly causal expanding-window online S7 stacking (with geometric/strided refitting).

    For each rolling window w in 0..W-1:
      - Start from pre-window-0 fold (`val_fold_0`, `val_preds_0`) which matches `first_origin_v1` at w=0.
      - Include earlier completed window (s, k) with k < w ONLY IF orig_lens[s][w] >= orig_lens[s][k] + H_test.
      - Slice y_true_{s,k} strictly from `rolling_histories[s][w]` (or `causal_targets_by_w[w][(s, k)]`
        populated exclusively from window w's input array before truncation).
      - Refit S7 weights on a deterministic causal schedule (<= max_refits total refits, always including w=0);
        intermediate windows reuse the most recent earlier refit weights (100% strictly causal, ~15x faster).
    """
    kw = dict(fit_kwargs or {})
    period = int(val_fold_0["period"])
    K = len(keep_names)
    pooled_out: list[np.ndarray | None] = [None] * (n_series * n_windows)
    diag_by_w: list[dict] = []

    if n_windows <= max_refits:
        refit_ws = set(range(n_windows))
    else:
        early = {0, 1, 2, 4}
        rem_n = max(1, int(max_refits) - len(early))
        spaced = {int(x) for x in np.linspace(5, n_windows - 1, rem_n, dtype=int)}
        refit_ws = {w for w in (early | spaced) if 0 <= w < n_windows}

    base_ctx = list(val_fold_0.get("ctx") or [])
    base_y = list(val_fold_0.get("y_true") or [])
    base_n_items_orig = int(val_fold_0.get("n_items_orig", len(base_ctx)))
    base_H = int(val_fold_0.get("H_val", 0))
    base_preds = [list(val_preds_0.get(n) or []) for n in keep_names]
    base_verrs = {
        n: (compute_val_mase(base_ctx, base_y, base_preds[i], period) if (len(base_ctx) > 0 and len(base_preds[i]) == len(base_ctx)) else None)
        for i, n in enumerate(keep_names)
    }

    last_w_hk: np.ndarray | None = None
    last_diag: dict | None = None

    for w in range(n_windows):
        if w not in refit_ws and last_w_hk is not None and last_diag is not None:
            d_reuse = dict(last_diag)
            d_reuse["w"] = w
            d_reuse["reused"] = True
            diag_by_w.append(d_reuse)
            exps_w = [[rolling_preds[n][s * n_windows + w] for s in range(n_series)] for n in keep_names]
            pooled_w = pool_task_list_hweights(exps_w, last_w_hk)
            for s in range(n_series):
                pooled_out[s * n_windows + w] = pooled_w[s]
            continue

        completed_pairs: list[tuple[int, int, np.ndarray]] = []
        if w > 0:
            ct_w = causal_targets_by_w.get(w, {}) if causal_targets_by_w is not None else {}
            for s in range(n_series):
                len_w = int(orig_lens[s][w])
                hist_w = np.atleast_2d(np.asarray(rolling_histories[s][w], dtype=np.float32))
                for k in range(w):
                    len_k = int(orig_lens[s][k])
                    if len_w < len_k + H_test:
                        continue
                    yt = None
                    if (s, k) in ct_w:
                        yt = np.atleast_2d(np.asarray(ct_w[(s, k)], dtype=np.float32))
                    else:
                        tail_start = len_w - hist_w.shape[-1] if (history_tail_max is not None or hist_w.shape[-1] < len_w) else 0
                        if len_k >= tail_start:
                            a = len_k - tail_start
                            b = a + H_test
                            if b <= hist_w.shape[-1]:
                                yt = hist_w[:, a:b].copy()
                    if yt is None or yt.shape[-1] != H_test:
                        continue
                    ctx_k = np.atleast_2d(np.asarray(rolling_histories[s][k], dtype=np.float32))
                    if not np.isfinite(ctx_k).any(axis=-1).all() or not np.isfinite(yt).any():
                        continue
                    if min_target_std > 0.0:
                        yt_fin = yt[np.isfinite(yt)]
                        if yt_fin.size == 0 or float(np.std(yt_fin)) <= min_target_std:
                            continue
                    completed_pairs.append((s, k, yt))

        if completed_pairs and len(completed_pairs) > max_online_items:
            idx_sub = np.linspace(0, len(completed_pairs) - 1, max_online_items, dtype=int)
            completed_pairs = [completed_pairs[int(j)] for j in idx_sub]

        if not completed_pairs:
            vf_w = dict(val_fold_0)
            vpreds_w = base_preds
            verrs_w = base_verrs
            n_online = 0
        else:
            on_ctx = [np.atleast_2d(np.asarray(rolling_histories[s][k], dtype=np.float32)) for s, k, _ in completed_pairs]
            on_y = [yt for _, _, yt in completed_pairs]
            on_preds = [
                [rolling_preds[n][s * n_windows + k] for s, k, _ in completed_pairs]
                for n in keep_names
            ]
            if base_ctx and base_H == H_test and all(len(bp) == len(base_ctx) for bp in base_preds):
                ctx_w = base_ctx + on_ctx
                y_w = base_y + on_y
                vpreds_w = [base_preds[i] + on_preds[i] for i in range(K)]
                uniq_s = len({s for s, _, _ in completed_pairs})
                n_items_orig_w = max(base_n_items_orig, uniq_s)
            else:
                ctx_w = on_ctx
                y_w = on_y
                vpreds_w = on_preds
                n_items_orig_w = len({s for s, _, _ in completed_pairs})

            vf_w = {
                "suite": val_fold_0.get("suite", ""),
                "H_val": int(H_test),
                "n_val": len(ctx_w),
                "n_items_orig": int(n_items_orig_w),
                "freq": val_fold_0.get("freq", ""),
                "period": period,
                "ctx": ctx_w,
                "y_true": y_w,
            }
            verrs_w = {
                n: compute_val_mase(ctx_w, y_w, vpreds_w[i], period)
                for i, n in enumerate(keep_names)
            }
            n_online = len(completed_pairs)

        w_glob, w_hk, bins, info = fit_s7_eb_v2(
            vf_w, verrs_w, vpreds_w, keep_names, fam_map, H_test, ref_key=ref_key, **kw
        )
        cur_diag = {
            "w": w,
            "reused": False,
            "n_online": n_online,
            "n_val": int(vf_w.get("n_val", 0)),
            "n_eff": int(info.get("n_eff", 0)),
            "alpha_eb": float(info.get("alpha_eb", 0.0)),
            "t_ens": float(info.get("t_ens", 0.0)),
            "weights": {keep_names[i]: round(float(w_glob[i]), 4) for i in range(K) if float(w_glob[i]) > 1e-4},
        }
        diag_by_w.append(cur_diag)
        last_w_hk = w_hk
        last_diag = cur_diag

        exps_w = [[rolling_preds[n][s * n_windows + w] for s in range(n_series)] for n in keep_names]
        pooled_w = pool_task_list_hweights(exps_w, w_hk)
        for s in range(n_series):
            pooled_out[s * n_windows + w] = pooled_w[s]

    return pooled_out, diag_by_w


def is_subdaily_freq(freq: str | None) -> bool:
    """Strictly determine whether a pandas frequency string is subdaily (supports legacy T/H/S and never matches W-SUN/MS/QS)."""
    if not freq:
        return False
    s = str(freq).strip()
    try:
        off = pd.tseries.frequencies.to_offset(s)
        unit = off.rule_code.split("-", 1)[0]
        return unit in {"h", "H", "min", "T", "s", "S", "ms", "L", "us", "U", "ns", "N"}
    except Exception:
        import re
        m = re.match(r"^\d*\s*([A-Za-z]+)(?:-.*)?$", s)
        if not m:
            return False
        unit = m.group(1)
        return unit in {"h", "H", "min", "T", "s", "S", "ms", "L", "us", "U", "ns", "N"}


def _trimmed_mean_and_se(vals: np.ndarray, trim_frac: float = 0.1) -> tuple[float, float]:
    """Robust mean and standard error along 1D finite array."""
    v = vals[np.isfinite(vals)]
    n = v.size
    if n == 0:
        return 0.0, 1e9
    if n >= 5 and trim_frac > 0.0:
        k = int(math.floor(n * trim_frac))
        if k > 0 and n - 2 * k >= 3:
            vs = np.sort(v)
            v = vs[k : n - k]
            n = v.size
    mu = float(np.mean(v))
    if n < 2:
        return mu, 1e9
    sd = float(np.std(v, ddof=1))
    return mu, sd / math.sqrt(n)


def apply_online_residual_correction(
    rolling_histories: list[list[np.ndarray]],
    orig_lens: list[list[int]],
    base_preds: list[np.ndarray],
    H_test: int,
    *,
    n_series: int,
    n_windows: int,
    period: int = 1,
    causal_targets_by_w: dict[int, dict[tuple[int, int], np.ndarray]] | None = None,
    history_tail_max: int | None = None,
    min_completed_windows: int = 3,
    t_min: float = 2.0,
    eb_scale: float = 1.5,
    shrink_tau: float = 6.0,
    max_shift_iqr_frac: float = 0.35,
    use_horizon_profile: bool = True,
) -> tuple[list[np.ndarray], list[dict]]:
    """Strictly causal expanding-window empirical-Bayes residual bias corrector.

    For each rolling window w in 0..W-1:
      - w == 0: returns base_preds untouched.
      - w > 0: collects ONLY completed earlier windows (s, k) with k < w and
        orig_lens[s][w] >= orig_lens[s][k] + H_test, extracting y_true_{s,k} strictly
        from rolling_histories[s][w] (or causal_targets_by_w[w][(s, k)] populated only
        from window w's own input history).
      - Fits a robust trimmed-mean residual shift per (s, c) [scalar or shrunk horizon profile],
        strictly gated by |t| >= t_min and shrunk via empirical Bayes:
            alpha = max(0, 1 - (eb_scale / |t|)^2) * (n / (n + shrink_tau))
      - Clamps shift magnitude to <= max_shift_iqr_frac * (q90 - q10) per horizon step
        to protect probabilistic calibration (CRPS/WQL).
      - Preserves non-negativity when the window-w history is non-negative and enforces monotonicity.
    """
    del period  # reserved for future seasonal residual variants
    out: list[np.ndarray] = [None] * (n_series * n_windows)  # type: ignore[list-item]
    diags: list[dict] = []

    for w in range(n_windows):
        n_corrected = 0
        shifts_abs: list[float] = []
        ct_w = causal_targets_by_w.get(w, {}) if causal_targets_by_w is not None else {}

        for s in range(n_series):
            idx_w = s * n_windows + w
            pred_w = np.asarray(base_preds[idx_w], dtype=np.float32).copy()
            if w == 0:
                out[idx_w] = enforce_monotonic(pred_w, "online_res_w0")
                continue

            len_w = int(orig_lens[s][w])
            hist_w = np.atleast_2d(np.asarray(rolling_histories[s][w], dtype=np.float32))
            C = pred_w.shape[0]
            res_list: list[np.ndarray] = []

            for k in range(w):
                len_k = int(orig_lens[s][k])
                if len_w < len_k + H_test:
                    continue
                yt = None
                if (s, k) in ct_w:
                    yt = np.atleast_2d(np.asarray(ct_w[(s, k)], dtype=np.float32))
                else:
                    tail_start = len_w - hist_w.shape[-1] if (history_tail_max is not None or hist_w.shape[-1] < len_w) else 0
                    if len_k >= tail_start:
                        a = len_k - tail_start
                        b = a + H_test
                        if b <= hist_w.shape[-1]:
                            yt = hist_w[:, a:b]
                if yt is None or yt.shape != (C, H_test):
                    continue
                q50_k = np.asarray(base_preds[s * n_windows + k], dtype=np.float64)[:, :, 4]
                r_k = yt.astype(np.float64) - q50_k
                if np.isfinite(r_k).any():
                    res_list.append(r_k)

            n_comp = len(res_list)
            if n_comp < min_completed_windows:
                out[idx_w] = enforce_monotonic(pred_w, "online_res_skip")
                continue

            R = np.stack(res_list, axis=0)  # (n_comp, C, H_test)
            spread = np.maximum(pred_w[:, :, 8].astype(np.float64) - pred_w[:, :, 0].astype(np.float64), 0.0)
            changed = False

            for c in range(C):
                Rc = R[:, c, :]  # (n_comp, H_test)
                # Window-level scalar mean residual per completed window (low variance for t-test)
                win_means = np.array(
                    [float(np.nanmean(Rc[j])) if np.isfinite(Rc[j]).any() else np.nan for j in range(n_comp)],
                    dtype=np.float64,
                )
                mu_glob, se_glob = _trimmed_mean_and_se(win_means, trim_frac=0.1)
                n_fin = int(np.isfinite(win_means).sum())
                if n_fin < min_completed_windows or not math.isfinite(mu_glob):
                    continue
                t_stat = abs(mu_glob) / max(se_glob, 1e-8)
                if t_stat < t_min:
                    continue
                alpha_glob = max(0.0, 1.0 - (eb_scale / max(t_stat, 1e-8)) ** 2) * (n_fin / (n_fin + shrink_tau))
                if alpha_glob <= 1e-4:
                    continue

                if use_horizon_profile and n_fin >= max(min_completed_windows + 2, 5):
                    # Shrink horizon-specific trimmed mean toward the significant global bias
                    delta_h = np.empty(H_test, dtype=np.float64)
                    for h in range(H_test):
                        mu_h, se_h = _trimmed_mean_and_se(Rc[:, h], trim_frac=0.1)
                        n_h = int(np.isfinite(Rc[:, h]).sum())
                        if n_h >= min_completed_windows and math.isfinite(mu_h) and se_h < 1e8:
                            # Combine global bias with horizon deviation only when deviation is well-supported
                            w_h = n_h / (n_h + 2.0 * shrink_tau)
                            delta_h[h] = alpha_glob * ((1.0 - w_h) * mu_glob + w_h * mu_h)
                        else:
                            delta_h[h] = alpha_glob * mu_glob
                else:
                    delta_h = np.full(H_test, alpha_glob * mu_glob, dtype=np.float64)

                # Clamp magnitude relative to forecast uncertainty interval (q90 - q10)
                cap_h = max_shift_iqr_frac * spread[c]
                delta_h = np.where(cap_h > 0.0, np.clip(delta_h, -cap_h, cap_h), 0.0)
                pred_w[c] = pred_w[c] + delta_h[:, None].astype(np.float32)

                # Preserve non-negativity strictly from window-w history
                hist_c = hist_w[c]
                fin_h = hist_c[np.isfinite(hist_c)]
                if fin_h.size > 0 and float(np.min(fin_h)) >= 0.0:
                    pred_w[c] = np.maximum(pred_w[c], 0.0)

                changed = True
                shifts_abs.append(float(np.mean(np.abs(delta_h))))

            if changed:
                n_corrected += 1
            out[idx_w] = enforce_monotonic(pred_w, "online_res_out")

        diags.append({
            "w": w,
            "n_corrected": n_corrected,
            "mean_abs_shift": round(float(np.mean(shifts_abs)), 5) if shifts_abs else 0.0,
        })

    return out, diags
