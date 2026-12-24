"""Pure-NumPy causal Empirical-Bayes quantile stacker with flat-window guard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def enforce_quantile_monotonicity(quantiles: np.ndarray) -> np.ndarray:
    """Sort quantile predictions along the last axis to prevent quantile crossing."""
    arr = np.asarray(quantiles, dtype=np.float64)
    return np.sort(arr, axis=-1)


def compute_mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    history: np.ndarray,
    season_length: int = 1,
) -> float | None:
    """Compute MASE for a single 1D series, returning ``None`` on degenerate inputs."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    hist = np.asarray(history, dtype=np.float64).reshape(-1)
    hist = hist[np.isfinite(hist)]
    valid = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(valid) or hist.size < 2:
        return None
    m = max(1, int(season_length))
    if hist.size > m:
        scale = float(np.mean(np.abs(hist[m:] - hist[:-m])))
    else:
        scale = float(np.mean(np.abs(np.diff(hist))))
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    return float(np.mean(np.abs(yt[valid] - yp[valid])) / scale)


def fit_causal_eb_weights(
    val_targets: Sequence[np.ndarray],
    val_preds: Mapping[str, Sequence[np.ndarray]],
    anchor: str,
    *,
    val_histories: Sequence[np.ndarray] | None = None,
    season_length: int = 1,
    min_target_std: float = 1e-6,
    eb_scale: float = 0.75,
    t_ens_min: float = 1.5,
    min_n_eff: int = 6,
) -> dict[str, float]:
    """Fit causal Empirical-Bayes weights over ``val_preds`` with flat-window guarding.

    Any validation window whose finite target standard deviation is strictly below
    ``min_target_std`` (e.g., nighttime-zero solar or constant-fill series) is excluded
    from weight estimation so flat targets cannot distort model rankings.

    If fewer than ``min_n_eff`` valid windows remain or the ensemble fails to clear the
    signal-to-noise gate ``t_ens_min``, returns 100% weight on ``anchor``.
    """
    names = list(val_preds.keys())
    if not names:
        raise ValueError("val_preds must contain at least one expert.")
    if anchor not in val_preds:
        anchor = names[0]
    fallback = {n: (1.0 if n == anchor else 0.0) for n in names}
    if len(names) == 1 or len(val_targets) == 0:
        return fallback

    # 1. Flat/nighttime-zero window guard
    keep_idx: list[int] = []
    for i, yt_raw in enumerate(val_targets):
        yt = np.asarray(yt_raw, dtype=np.float64).reshape(-1)
        yt_fin = yt[np.isfinite(yt)]
        if yt_fin.size < 2:
            continue
        if float(np.std(yt_fin)) < float(min_target_std):
            continue
        keep_idx.append(i)

    n_eff = len(keep_idx)
    if n_eff < int(min_n_eff):
        return fallback

    # 2. Compute per-window errors (normalized by scale when histories provided)
    err_matrix = np.full((n_eff, len(names)), np.nan, dtype=np.float64)
    for row, idx in enumerate(keep_idx):
        yt = np.asarray(val_targets[idx], dtype=np.float64).reshape(-1)
        hist = None
        if val_histories is not None and idx < len(val_histories):
            hist = np.asarray(val_histories[idx], dtype=np.float64).reshape(-1)
        for col, name in enumerate(names):
            yp = np.asarray(val_preds[name][idx], dtype=np.float64).reshape(-1)
            n_cmp = min(yt.size, yp.size)
            if n_cmp == 0:
                continue
            if hist is not None:
                val = compute_mase(yt[:n_cmp], yp[:n_cmp], hist, season_length=season_length)
                if val is not None:
                    err_matrix[row, col] = val
            else:
                v = np.isfinite(yt[:n_cmp]) & np.isfinite(yp[:n_cmp])
                if np.any(v):
                    err_matrix[row, col] = float(np.mean(np.abs(yt[:n_cmp][v] - yp[:n_cmp][v])))

    anchor_col = names.index(anchor)
    anchor_err = err_matrix[:, anchor_col]
    valid_rows = np.all(np.isfinite(err_matrix), axis=1) & (anchor_err > 1e-12)
    if int(np.sum(valid_rows)) < int(min_n_eff):
        return fallback

    E = err_matrix[valid_rows]
    a_err = E[:, anchor_col]
    # Positive log-gain means expert beats the anchor
    log_gain = np.log(np.maximum(a_err[:, None], 1e-12)) - np.log(np.maximum(E, 1e-12))
    mean_gain = np.mean(log_gain, axis=0)
    se_gain = np.std(log_gain, axis=0, ddof=1) / np.sqrt(E.shape[0])
    t_stats = np.divide(
        mean_gain,
        np.maximum(se_gain, 1e-12),
        out=np.zeros_like(mean_gain),
        where=se_gain > 0,
    )
    t_stats[anchor_col] = 0.0

    # Gate non-anchor experts unless they show positive evidence exceeding t_ens_min
    active = (np.arange(len(names)) == anchor_col) | ((mean_gain > 0.0) & (t_stats >= float(t_ens_min)))
    if int(np.sum(active)) <= 1:
        return fallback

    # Inverse-error softmax with Empirical-Bayes shrinkage toward the anchor
    scores = np.where(active, float(eb_scale) * np.maximum(mean_gain, 0.0), -np.inf)
    scores[anchor_col] = 0.0
    max_s = np.max(scores[active])
    raw_w = np.zeros(len(names), dtype=np.float64)
    raw_w[active] = np.exp(scores[active] - max_s)
    total = float(np.sum(raw_w))
    if not np.isfinite(total) or total <= 0.0:
        return fallback
    norm_w = raw_w / total
    return {n: float(norm_w[i]) for i, n in enumerate(names)}


def blend_quantiles(
    preds_by_expert: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
) -> np.ndarray:
    """Blend quantile arrays ``(N, H, Q)`` using normalized ``weights``."""
    out: np.ndarray | None = None
    total_w = 0.0
    for name, w in weights.items():
        if w <= 0.0 or name not in preds_by_expert:
            continue
        arr = np.asarray(preds_by_expert[name], dtype=np.float64)
        if out is None:
            out = w * arr
        else:
            out = out + w * arr
        total_w += w
    if out is None or total_w <= 0.0:
        raise ValueError("Cannot blend quantiles with empty predictions or zero total weight.")
    return enforce_quantile_monotonicity(out / total_w)
