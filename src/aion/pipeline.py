"""User-facing AION forecasting pipeline with a Chronos-2-compatible API."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DEFAULT_QUANTILE_LEVELS, VALID_SIZES, AionConfig
from .router import blend_quantiles, enforce_quantile_monotonicity, fit_causal_eb_weights

logger = logging.getLogger(__name__)


def _normal_ppf_approx(p: float) -> float:
    """Acklam's rational approximation to the standard normal inverse CDF."""
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = np.sqrt(-2.0 * np.log(p))
        return float(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / float(
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p > phigh:
        q = np.sqrt(-2.0 * np.log(1.0 - p))
        return -float(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / float(
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    q = p - 0.5
    r = q * q
    return float(((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / float(
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    )


def _infer_season_length(freq: str | None) -> int:
    if not freq:
        return 1
    f = str(freq).upper()
    if any(tok in f for tok in ("15T", "15MIN")):
        return 96
    if any(tok in f for tok in ("30T", "30MIN")):
        return 48
    if f.endswith("H") or "1H" in f:
        return 24
    if f.startswith("B"):
        return 5
    if f.startswith("D"):
        return 7
    if f.startswith("W"):
        return 52
    if f.startswith("M"):
        return 12
    if f.startswith("Q"):
        return 4
    return 1


def _infer_pandas_freq(ts: pd.Series) -> str:
    dt = pd.to_datetime(ts).sort_values()
    if len(dt) >= 3:
        try:
            inferred = pd.infer_freq(dt)
            if inferred:
                return inferred
        except (TypeError, ValueError):
            pass
    if len(dt) >= 2:
        diffs = dt.diff().dropna()
        med = diffs.median()
        if pd.notna(med) and med > pd.Timedelta(0):
            return pd.tseries.frequencies.to_offset(med).freqstr
    return "D"


def _make_future_timestamps(last_ts: pd.Timestamp, prediction_length: int, freq: str) -> pd.DatetimeIndex:
    offset = pd.tseries.frequencies.to_offset(freq)
    return pd.date_range(start=last_ts + offset, periods=prediction_length, freq=offset)


def _to_pandas_df(df: Any) -> pd.DataFrame:
    """Convert Pandas or Polars DataFrames to a Pandas DataFrame copy."""
    if isinstance(df, pd.DataFrame):
        return df.copy()
    if hasattr(df, "to_pandas") and callable(df.to_pandas):
        return df.to_pandas()
    raise TypeError(f"Expected a pandas or polars DataFrame, got {type(df).__name__}.")


def _extract_1d_series_list(inputs: Any) -> list[np.ndarray]:
    """Normalize 1D/2D NumPy arrays, lists of arrays, or PyTorch tensors to list[1D float64]."""
    if hasattr(inputs, "detach") and hasattr(inputs, "cpu") and hasattr(inputs, "numpy"):
        inputs = inputs.detach().cpu().numpy()
    if isinstance(inputs, np.ndarray):
        if inputs.ndim == 1:
            return [np.asarray(inputs, dtype=np.float64)]
        if inputs.ndim == 2:
            return [np.asarray(inputs[i], dtype=np.float64) for i in range(inputs.shape[0])]
        raise ValueError(f"Expected 1D or 2D array, got shape {inputs.shape}.")
    if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
        out: list[np.ndarray] = []
        for item in inputs:
            if hasattr(item, "detach") and hasattr(item, "cpu") and hasattr(item, "numpy"):
                item = item.detach().cpu().numpy()
            arr = np.asarray(item, dtype=np.float64).reshape(-1)
            out.append(arr)
        return out
    raise TypeError(f"Unsupported inputs type: {type(inputs).__name__}.")


class _StatisticalBaselineExpert:
    """Pure-NumPy seasonal-naive + damped-trend probabilistic baseline expert.

    Works on bare CPU environments with zero optional ML dependencies and handles
    NaNs and constant/flat-zero windows gracefully.
    """

    name = "seasonal_naive_damped"

    def predict_quantiles(
        self,
        series_list: Sequence[np.ndarray],
        prediction_length: int,
        quantile_levels: Sequence[float],
        season_length: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(series_list)
        h = int(prediction_length)
        z = np.array([_normal_ppf_approx(q) for q in quantile_levels], dtype=np.float64)
        quantiles = np.zeros((n, h, len(z)), dtype=np.float64)
        means = np.zeros((n, h), dtype=np.float64)
        steps = np.arange(1, h + 1, dtype=np.float64)

        for i, raw in enumerate(series_list):
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
            fin = arr[np.isfinite(arr)]
            if fin.size == 0:
                continue
            level = float(fin[-1])
            if fin.size == 1:
                means[i, :] = level
                quantiles[i, :, :] = level
                continue

            # Damped local trend estimated from recent tail
            tail = fin[-min(fin.size, 64) :]
            diffs = np.diff(tail)
            slope = float(np.median(diffs)) if diffs.size > 0 else 0.0
            phi = 0.85
            damped_drift = slope * phi * (1.0 - phi**steps) / (1.0 - phi)

            # Seasonal component when sufficient history exists
            m = max(1, int(season_length))
            if m > 1 and fin.size >= m:
                last_season = fin[-m:]
                rep = np.resize(last_season, h)
                point = 0.65 * rep + 0.35 * (level + damped_drift)
                resid = fin[m:] - fin[:-m] if fin.size > m else diffs
            else:
                point = level + damped_drift
                resid = diffs

            # Residual scale with flat-series guard
            sigma_base = float(np.std(resid)) if resid.size > 0 else 0.0
            if not np.isfinite(sigma_base) or sigma_base < 1e-12:
                spread = np.zeros((h, 1), dtype=np.float64)
            else:
                spread = (sigma_base * np.sqrt(steps))[:, None]

            means[i, :] = point
            quantiles[i, :, :] = point[:, None] + spread * z[None, :]

        return enforce_quantile_monotonicity(quantiles), means


def _load_optional_chronos_expert(
    hf_backbone: str | None,
    device_map: str = "auto",
) -> Any | None:
    """Lazily load an optional Apache-2.0 Chronos backbone if installed."""
    if not hf_backbone:
        return None
    try:
        from chronos import BaseChronosPipeline  # type: ignore[import-not-found]
    except ImportError:
        logger.debug("Optional dependency 'chronos-forecasting' not installed; using built-in baseline.")
        return None
    try:
        return BaseChronosPipeline.from_pretrained(hf_backbone, device_map=device_map)
    except Exception as exc:  # pragma: no cover - depends on network/optional weights
        logger.warning("Could not load optional backbone %s (%s); falling back to baseline.", hf_backbone, exc)
        return None


class AionPipeline:
    """Zero-shot probabilistic forecasting pipeline compatible with Chronos-2's ``predict_df`` API.

    Example:
        >>> from aion import AionPipeline
        >>> pipeline = AionPipeline.from_pretrained("small")
        >>> forecast_df = pipeline.predict_df(df, prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
    """

    def __init__(
        self,
        config: AionConfig,
        *,
        device_map: str = "auto",
        load_optional_backbone: bool = False,
    ) -> None:
        self.config = config
        self.device_map = device_map
        self._baseline = _StatisticalBaselineExpert()
        self._backbone = (
            _load_optional_chronos_expert(config.hf_backbone, device_map=device_map)
            if load_optional_backbone
            else None
        )
        self.active_experts: list[str] = [self._baseline.name]
        if self._backbone is not None and config.hf_backbone:
            self.active_experts.append(config.hf_backbone)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = "small",
        *,
        device_map: str = "auto",
        mode: str | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        load_optional_backbone: bool = False,
    ) -> "AionPipeline":
        """Load an ``AionPipeline`` from a size alias, local directory, or Hugging Face repo ID."""
        config = AionConfig.from_pretrained(
            pretrained_model_name_or_path,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
        )
        if mode is not None:
            config.mode = str(mode)
        return cls(
            config,
            device_map=device_map,
            load_optional_backbone=load_optional_backbone,
        )

    def _run_optional_backbone(
        self,
        series_list: Sequence[np.ndarray],
        prediction_length: int,
        quantile_levels: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if self._backbone is None:
            return None
        try:
            q_out, m_out = self._backbone.predict_quantiles(
                inputs=list(series_list),
                prediction_length=int(prediction_length),
                quantile_levels=list(quantile_levels),
            )
            q_arr = np.asarray(q_out, dtype=np.float64)
            m_arr = np.asarray(m_out, dtype=np.float64)
            return enforce_quantile_monotonicity(q_arr), m_arr
        except Exception as exc:  # pragma: no cover - optional dependency path
            logger.warning("Optional backbone failed (%s); falling back to built-in baseline.", exc)
            return None

    def predict_quantiles(
        self,
        inputs: Any,
        prediction_length: int = 24,
        quantile_levels: Sequence[float] | None = None,
        *,
        freq: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate probabilistic quantile forecasts from NumPy arrays, lists, or PyTorch tensors.

        Returns:
            ``(quantiles, mean)`` with shapes ``(N, prediction_length, Q)`` and ``(N, prediction_length)``.
        """
        if prediction_length <= 0:
            raise ValueError("prediction_length must be a positive integer.")
        q_levels = tuple(float(q) for q in (quantile_levels or self.config.quantile_levels))
        series_list = _extract_1d_series_list(inputs)
        if not series_list:
            return (
                np.empty((0, prediction_length, len(q_levels)), dtype=np.float64),
                np.empty((0, prediction_length), dtype=np.float64),
            )

        season_len = _infer_season_length(freq)
        base_q, base_m = self._baseline.predict_quantiles(
            series_list, prediction_length, q_levels, season_length=season_len
        )
        nn_res = self._run_optional_backbone(series_list, prediction_length, q_levels)
        if nn_res is None:
            return base_q, base_m

        nn_q, nn_m = nn_res
        anchor_name = self.config.hf_backbone or "backbone"
        # Causal Empirical-Bayes stacking on the trailing pre-test prefix when long enough
        val_targets: list[np.ndarray] = []
        val_histories: list[np.ndarray] = []
        val_base_preds: list[np.ndarray] = []
        val_nn_preds: list[np.ndarray] = []
        h_val = min(prediction_length, 24)
        for arr in series_list:
            fin = arr[np.isfinite(arr)]
            if fin.size >= h_val + 16:
                val_histories.append(fin[:-h_val])
                val_targets.append(fin[-h_val:])
        if val_histories:
            _, b_vm = self._baseline.predict_quantiles(val_histories, h_val, (0.5,), season_length=season_len)
            val_base_preds = [b_vm[i] for i in range(len(val_histories))]
            val_nn_res = self._run_optional_backbone(val_histories, h_val, (0.5,))
            if val_nn_res is not None:
                val_nn_preds = [val_nn_res[1][i] for i in range(len(val_histories))]

        rcfg = self.config.router
        if val_nn_preds:
            weights = fit_causal_eb_weights(
                val_targets,
                {anchor_name: val_nn_preds, self._baseline.name: val_base_preds},
                anchor=anchor_name,
                val_histories=val_histories,
                season_length=season_len,
                min_target_std=float(rcfg.get("min_target_std", 1e-6)),
                eb_scale=float(rcfg.get("eb_scale", 0.75)),
                t_ens_min=float(rcfg.get("t_ens_min", 1.5)),
                min_n_eff=int(rcfg.get("min_n_eff", 6)),
            )
        else:
            weights = {anchor_name: 1.0, self._baseline.name: 0.0}

        blended_q = blend_quantiles({anchor_name: nn_q, self._baseline.name: base_q}, weights)
        blended_m = weights[anchor_name] * nn_m + weights[self._baseline.name] * base_m
        return blended_q, blended_m

    def predict_df(
        self,
        df: Any,
        future_df: Any | None = None,
        prediction_length: int = 24,
        quantile_levels: Sequence[float] | None = None,
        *,
        id_column: str = "item_id",
        timestamp_column: str = "timestamp",
        target: str | Sequence[str] = "target",
        freq: str | None = None,
    ) -> pd.DataFrame:
        """Chronos-2-compatible DataFrame forecasting API (supports Pandas and Polars).

        Returns a DataFrame with columns:
        ``[id_column, timestamp_column, "predictions", "<q1>", "<q2>", ...]``
        (plus ``"target_name"`` when ``target`` is a list of multiple columns).
        """
        del future_df  # Reserved for API compatibility with future-covariate pipelines.
        pdf = _to_pandas_df(df)
        q_levels = tuple(float(q) for q in (quantile_levels or (0.1, 0.5, 0.9)))
        target_cols = [target] if isinstance(target, str) else list(target)
        multi_target = not isinstance(target, str)

        for req in (id_column, timestamp_column, *target_cols):
            if req not in pdf.columns:
                raise ValueError(f"Column {req!r} not found in input DataFrame (columns={list(pdf.columns)}).")

        pdf[timestamp_column] = pd.to_datetime(pdf[timestamp_column])
        q_col_names = [f"{q:g}" for q in q_levels]
        frames: list[pd.DataFrame] = []

        for t_col in target_cols:
            grouped = list(pdf.sort_values([id_column, timestamp_column]).groupby(id_column, sort=False))
            series_list = [grp[t_col].to_numpy(dtype=np.float64) for _, grp in grouped]
            inferred_freqs = [freq or _infer_pandas_freq(grp[timestamp_column]) for _, grp in grouped]

            for idx, (item_id, grp) in enumerate(grouped):
                item_freq = inferred_freqs[idx]
                q_arr, m_arr = self.predict_quantiles(
                    [series_list[idx]],
                    prediction_length=prediction_length,
                    quantile_levels=q_levels,
                    freq=item_freq,
                )
                last_ts = grp[timestamp_column].iloc[-1]
                future_ts = _make_future_timestamps(last_ts, prediction_length, item_freq)
                med_idx = int(np.argmin(np.abs(np.array(q_levels) - 0.5)))
                row: dict[str, Any] = {
                    id_column: item_id,
                    timestamp_column: future_ts,
                }
                if multi_target:
                    row["target_name"] = t_col
                row["predictions"] = q_arr[0, :, med_idx] if abs(q_levels[med_idx] - 0.5) < 1e-6 else m_arr[0]
                for qi, qname in enumerate(q_col_names):
                    row[qname] = q_arr[0, :, qi]
                frames.append(pd.DataFrame(row))

        if not frames:
            cols = [id_column, timestamp_column] + (["target_name"] if multi_target else []) + ["predictions"] + q_col_names
            return pd.DataFrame(columns=cols)
        return pd.concat(frames, ignore_index=True)


def forecast_df(
    df: Any,
    prediction_length: int = 24,
    *,
    model: str | Path = "small",
    quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
    id_column: str = "item_id",
    timestamp_column: str = "timestamp",
    target: str | Sequence[str] = "target",
    freq: str | None = None,
    device_map: str = "auto",
) -> pd.DataFrame:
    """One-call convenience wrapper around ``AionPipeline.from_pretrained(...).predict_df(...)``."""
    pipeline = AionPipeline.from_pretrained(model, device_map=device_map)
    return pipeline.predict_df(
        df,
        prediction_length=prediction_length,
        quantile_levels=quantile_levels,
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
        freq=freq,
    )


__all__ = ["AionPipeline", "VALID_SIZES", "DEFAULT_QUANTILE_LEVELS", "forecast_df"]
