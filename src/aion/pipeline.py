"""AION forecasting pipeline: a Chronos-3 anchor plus gated open experts, with a ``predict_df`` API."""

from __future__ import annotations

import contextlib
import gc
import importlib.metadata
import logging
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import _ensemble as ens
from .config import ANCHORS, CHRONOS2, DEFAULT_QUANTILE_LEVELS, EXPERT_SETS, VALID_SIZES, AionConfig

logger = logging.getLogger(__name__)

_STATS = {
    "STAT_ridge_fourier": ens.forecast_1d_ridge_fourier,
    "STAT_damped_theta": ens.forecast_1d_damped_theta,
}
_FAMILIES = {
    "C2_raw": "C2",
    "T0_gamma_nosym": "T0",
    "T0_gamma_sym": "T0",
    "FS_flowstate_18M": "FS",
    "FM25_timesfm25": "FM25",
    "TT_toto2_2p5B": "Toto2",
    "TX2_gift": "TX2",
    "TX2_fev": "TX2",
    "PTFM_r1": "PTFM",
    "STAT_ridge_fourier": "STAT",
    "STAT_damped_theta": "STAT",
}
# Smaller Chronos-3 models join the large pool behind stricter gates, as benchmarked.
_LARGE_SUB_GATES = {"C3_base": 0.94, "C3_small": 0.92, "C3_lb_5050": 0.97}
_LEGACY_FREQ = {"H": "h", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns", "M": "ME", "Q": "QE", "Y": "YE", "A": "YE"}

Items = list[np.ndarray]


def _infer_pandas_freq(ts: pd.Series) -> str:
    dt = pd.to_datetime(ts).sort_values()
    if len(dt) >= 3:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # pandas is changing the return type; both are handled
                inferred = pd.infer_freq(dt)
            if inferred:
                return getattr(inferred, "freqstr", inferred)
        except (TypeError, ValueError):
            pass
    if len(dt) >= 2:
        diffs = dt.diff().dropna()
        med = diffs.median()
        if pd.notna(med) and med > pd.Timedelta(0):
            return pd.tseries.frequencies.to_offset(med).freqstr
    return "D"


def _normalize_freq(freq: str | None) -> str | None:
    """Accept pandas' retired aliases (``"H"``, ``"15T"``, ``"M"``) on every pandas version."""
    if not freq:
        return None
    text = str(freq).strip()
    digits = text[: len(text) - len(text.lstrip("0123456789"))]
    unit, dash, anchor = text[len(digits) :].partition("-")
    text = digits + _LEGACY_FREQ.get(unit, unit) + dash + anchor
    pd.tseries.frequencies.to_offset(text)  # raises ValueError on an unknown frequency
    return text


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


def _resolve_device(device_map: str) -> str:
    if device_map != "auto":
        return device_map
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_anchor(anchor: str) -> str:
    if anchor not in ("auto", "chronos-3", "chronos-2"):
        raise ValueError(f"Unknown anchor {anchor!r}; expected 'auto', 'chronos-3' or 'chronos-2'.")
    major = int(importlib.metadata.version("chronos-forecasting").split(".")[0])
    if anchor == "chronos-3" and major < 3:
        raise ImportError("The Chronos-3 anchor needs chronos-forecasting>=3.0.")
    if anchor == "auto":
        if major >= 3:
            return "chronos-3"
        logger.warning("chronos-forecasting %d.x is installed: anchoring on Chronos-2, so every AION size "
                       "gives the same forecast. Chronos-3 anchors need chronos-forecasting>=3.0.", major)
        return "chronos-2"
    return anchor


def _interpolate_quantiles(deciles: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """Map ``(H, 9)`` decile forecasts to the requested levels, all within [0.1, 0.9]."""
    return np.stack([np.interp(levels, ens.DECILES, row) for row in deciles.astype(np.float64)])


class AionPipeline:
    """Zero-shot probabilistic forecasting with a ``predict_df`` API like Chronos.

    Every forecast starts from the size-matched Chronos-3 anchor. The other experts are scored on
    each series' own held-out past, and take weight only when they beat the anchor there. That
    needs at least ``router["min_n_eff"]`` (6) usable series per call; with fewer, the forecast
    is the Chronos-3 anchor's.

    ``experts`` is ``"core"`` (Chronos-2 and two statistical models), ``"full"`` (every expert from
    the published benchmark; needs ``pip install "aion-forecast[full]"``), ``"anchor"``, or a list.

    ``anchor`` is ``"auto"``, ``"chronos-3"`` or ``"chronos-2"``. ``"auto"`` picks Chronos-3 when
    chronos-forecasting 3.x is installed, else Chronos-2 with a warning. AutoGluon needs 2.x.

    Example:
        >>> from aion import AionPipeline
        >>> pipeline = AionPipeline.from_pretrained("small")
        >>> forecast = pipeline.predict_df(df, prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
    """

    def __init__(
        self,
        config: AionConfig,
        *,
        device_map: str = "auto",
        experts: str | Sequence[str] = "core",
        cross_learning: bool = False,
        anchor: str = "auto",
    ) -> None:
        self.config = config
        self.device = _resolve_device(device_map)
        self.cross_learning = cross_learning
        if isinstance(experts, str):
            if experts == "config":
                names = list(config.experts)
            elif experts in EXPERT_SETS:
                names = list(EXPERT_SETS[experts])
                if experts == "full" and config.size == "large":
                    names = [*_LARGE_SUB_GATES, *names]
            else:
                raise ValueError(
                    f"Unknown expert set {experts!r}; expected 'config', one of {tuple(EXPERT_SETS)}, or a list."
                )
        else:
            names = list(experts)
        unknown = [n for n in names if n not in _FAMILIES and n not in _LARGE_SUB_GATES]
        if unknown:
            raise ValueError(f"Unknown experts {unknown}; expected names from {sorted(_FAMILIES)}.")
        self.anchor = _resolve_anchor(anchor)
        if self.anchor == "chronos-2":
            if cross_learning:
                raise ValueError("cross_learning needs the Chronos-3 anchor.")
            names = [n for n in names if n != "C2_raw" and n not in _LARGE_SUB_GATES]
        self.experts: list[str] = names
        self.anchor_name = f"C3_{config.size}" if self.anchor == "chronos-3" else "C2_raw"
        self.active_experts: list[str] = [self.anchor_name, *names]
        #: Mean weight per expert for each frequency group of the latest call.
        self.last_weights: list[dict[str, float]] = []
        self._check_expert_imports()
        self._anchor = self._load_chronos3(config.size) if self.anchor == "chronos-3" else self._load_chronos2()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = "small",
        *,
        device_map: str = "auto",
        experts: str | Sequence[str] = "core",
        cross_learning: bool = False,
        anchor: str = "auto",
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
    ) -> "AionPipeline":
        """Load from a size alias, local directory, or Hugging Face repo ID."""
        config = AionConfig.from_pretrained(
            pretrained_model_name_or_path, revision=revision, token=token, cache_dir=cache_dir
        )
        return cls(config, device_map=device_map, experts=experts, cross_learning=cross_learning, anchor=anchor)

    # ---- experts -------------------------------------------------------------------------------

    def _load_chronos3(self, size: str) -> Any:
        from chronos import BaseChronosPipeline

        return BaseChronosPipeline.from_pretrained(ANCHORS[size], device_map=self.device)

    def _load_chronos2(self) -> Any:
        from . import _experts

        # Same wrapper as the Chronos-2 expert, on the config's Chronos-2 checkpoint.
        return _experts.build_c2_array_predictor(
            defaultdict(int), device=self.device, model_id=self.config.hf_backbone or CHRONOS2
        )[1]

    def _predict_anchor(self, items: Items, horizon: int, freq: str | None) -> Items:
        if self.anchor == "chronos-3":
            return self._predict_chronos3(self._anchor, items, horizon, freq)
        period = ens.freq_to_period(freq or "")
        # Only used for a series Chronos-2 cannot score (no finite values left in its context).
        backup = [np.stack([ens.forecast_1d_damped_theta(c, horizon, period) for c in a[:, -ens.STAT_MAX_LEN :]]) for a in items]
        return self._anchor(items, horizon, backup, period)

    def _check_expert_imports(self) -> None:
        """Fail at load time, not mid-forecast, when an expert's library is missing."""
        import importlib.util

        modules = {
            "T0": "t0", "FS": "tsfm_public", "FM25": "timesfm", "Toto2": "toto2", "TX2": "tirex2", "PTFM": "tsfm_public",
        }
        wanted = {modules[_FAMILIES[n]] for n in self.experts if _FAMILIES.get(n) in modules}
        missing = sorted(m for m in wanted if importlib.util.find_spec(m) is None)
        if missing:
            raise ImportError(
                f"The selected experts need packages that are not installed: {', '.join(missing)}. "
                'Run: pip install "aion-forecast[full]" (Python 3.12 or 3.13).'
            )

    def _predict_chronos3(self, pipe: Any, items: Items, horizon: int, freq: str | None) -> Items:
        quantiles, _ = pipe.predict_quantiles(
            inputs=[{"target": a[0] if a.shape[0] == 1 else a} for a in items],
            prediction_length=horizon,
            quantile_levels=ens.DECILES.tolist(),
            batch_size=128,
            cross_learning=self.cross_learning,
            trend_differencing=ens.safe_needs_differencing(freq),
            clip_nonnegative=True,
            snap_integers=True,
        )
        return [np.asarray(q.float().cpu().numpy(), dtype=np.float32) for q in quantiles]

    def _expert_groups(self, freq: str | None) -> list[tuple[list[str], Callable[[], Any]]]:
        """Return ``(names, loader)`` pairs; each loader yields one predict function per name."""
        fb: defaultdict[str, int] = defaultdict(int)
        groups: list[tuple[list[str], Callable[[], Any]]] = []
        for name in ("C3_base", "C3_small"):
            if name in self.experts:

                def load_c3(size: str = name[3:]) -> Any:
                    pipe = self._load_chronos3(size)
                    return [lambda items, h, _fallback, _period: self._predict_chronos3(pipe, items, h, freq)]

                groups.append(([name], load_c3))

        def stat(fn: Callable[..., np.ndarray]) -> Callable[..., Items]:
            def predict(items: Items, h: int, _fallback: Items, period: int) -> Items:
                cut = [a[:, -ens.STAT_MAX_LEN :] for a in items]
                return [ens.apply_domain_postproc(np.stack([fn(c, h, period) for c in a]), a) for a in cut]

            return predict

        for name, fn in _STATS.items():
            if name in self.experts:
                groups.append(([name], lambda fn=fn: [stat(fn)]))

        def neural(builder: str, *args: Any) -> Callable[[], Any]:
            def load() -> Any:
                from . import _experts

                return list(getattr(_experts, builder)(*args, fb, device=self.device)[1:])

            return load

        for name, builder, args in (
            ("C2_raw", "build_c2_array_predictor", ()),
            ("TX2_gift", "build_tirex2_predictor", ("NX-AI/TiRex-2-gifteval-zs",)),
            ("TX2_fev", "build_tirex2_predictor", ("NX-AI/TiRex-2-fevbench",)),
            ("PTFM_r1", "build_ptfm_r1_predictor", ()),
            ("FS_flowstate_18M", "build_fs_predictor", ()),
            ("FM25_timesfm25", "build_fm25_predictor", ()),
            ("TT_toto2_2p5B", "build_toto2_predictor", ()),
        ):
            if name in self.experts:
                groups.append(([name], neural(builder, *args)))
        t0_names = ["T0_gamma_nosym", "T0_gamma_sym"]
        if any(n in self.experts for n in t0_names):
            groups.append((t0_names, neural("build_t0_predictors")))
        return groups

    # ---- ensemble ------------------------------------------------------------------------------

    def _forecast_group(self, items: Items, horizon: int, freq: str | None) -> tuple[Items, dict[str, float]]:
        """Forecast series that share a frequency, returning ``(C, H, 9)`` deciles and mean weights."""
        ref = self.anchor_name
        test = {ref: self._predict_anchor(items, horizon, freq)}
        fold = ens.build_multi_window_val_fold([(items, horizon)], freq or "")
        rcfg = self.config.router
        min_n_eff = int(rcfg.get("min_n_eff", 6))
        if not self.experts or min(fold["n_val"], fold["n_items_orig"]) < min_n_eff:
            if self.experts:
                logger.info("Fewer than %d usable series: returning the %s anchor forecast.", min_n_eff, self.anchor)
            return test[ref], {ref: 1.0}

        h_val, period = int(fold["H_val"]), int(fold["period"])
        val = {ref: self._predict_anchor(fold["ctx"], h_val, freq)}
        use_t0_sym = ens.safe_needs_differencing(freq)
        for names, load in self._expert_groups(freq):
            # Models are loaded one at a time so the full pool fits on a single GPU.
            with self._eager_on_cpu():
                predictors = load()
                for name, predict in zip(names, predictors, strict=True):
                    if name not in self.experts or (name == "T0_gamma_sym" and not use_t0_sym):
                        continue
                    test[name] = predict(items, horizon, test[ref], period)
                    val[name] = predict(fold["ctx"], h_val, val[ref], period)
            del predictors
            self._free_memory()
        if "C3_lb_5050" in self.experts and "C3_base" in test:
            test["C3_lb_5050"] = ens.pool_task_list([test[ref], test["C3_base"]], [0.5, 0.5])
            val["C3_lb_5050"] = ens.pool_task_list([val[ref], val["C3_base"]], [0.5, 0.5])

        names = list(test)
        families: dict[str, list[str]] = {}
        for name in names:
            # The fitting code calls the anchor's family "C3", whichever model is the anchor.
            families.setdefault("C3" if name == ref else _FAMILIES.get(name, "C3"), []).append(name)
        errors = {n: ens.compute_val_mase(fold["ctx"], fold["y_true"], val[n], period) for n in names}
        gates = {n: g for n, g in _LARGE_SUB_GATES.items() if n in names} or None
        _, weights, _, info = ens.fit_s7_eb_v2(
            fold, errors, [val[n] for n in names], names, families, horizon,
            ref_key=ref, sub_gates=gates, stat_names=set(_STATS), stat_max_mult=0.90,
            min_n_eff=min_n_eff,
            t_ens_min=float(rcfg.get("t_ens_min", 1.5)),
            eb_scale=float(rcfg.get("eb_scale", 0.75)),
            sub_t_min=float(rcfg.get("sub_t_min", 2.0)),
            use_n_items_orig=bool(rcfg.get("use_n_items_orig", True)),
        )
        logger.info("Ensemble fit: %s", info)
        mean_w = {n: float(w) for n, w in zip(names, weights.mean(axis=0), strict=True)}
        return ens.pool_task_list_hweights([test[n] for n in names], weights), mean_w

    def _eager_on_cpu(self) -> Any:
        """Skip ``torch.compile`` on CPU, where compiling takes minutes and saves seconds."""
        import torch

        if self.device.startswith("cuda"):
            return contextlib.nullcontext()
        return torch.compiler.set_stance("force_eager")

    def _free_memory(self) -> None:
        gc.collect()
        if self.device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

    def _forecast(self, series: Items, horizon: int, levels: Sequence[float], freqs: list[str | None]) -> np.ndarray:
        items = []
        for i, raw in enumerate(series):
            arr = np.where(np.isfinite(raw), raw, np.nan).astype(np.float32)[None, -ens.MAX_INPUT_LEN :]
            if not np.isfinite(arr).any():
                raise ValueError(f"Series {i} has no finite values to forecast from.")
            items.append(arr)
        by_freq: dict[str | None, list[int]] = {}
        for i, freq in enumerate(freqs):
            by_freq.setdefault(_normalize_freq(freq), []).append(i)
        out = np.empty((len(items), horizon, len(levels)), dtype=np.float64)
        self.last_weights = []
        for freq, idx in by_freq.items():
            deciles, weights = self._forecast_group([items[i] for i in idx], horizon, freq)
            self.last_weights.append(weights)
            for i, q in zip(idx, deciles, strict=True):
                out[i] = _interpolate_quantiles(q[0], levels)
        return out

    @staticmethod
    def _check_request(prediction_length: int, levels: Sequence[float]) -> tuple[float, ...]:
        if int(prediction_length) <= 0:
            raise ValueError("prediction_length must be a positive integer.")
        out = tuple(float(q) for q in levels)
        if not out or min(out) < 0.1 - 1e-9 or max(out) > 0.9 + 1e-9:
            raise ValueError(f"quantile_levels must lie between 0.1 and 0.9, got {out}.")
        return out

    # ---- public API ----------------------------------------------------------------------------

    def predict_quantiles(
        self,
        inputs: Any,
        prediction_length: int = 24,
        quantile_levels: Sequence[float] | None = None,
        *,
        freq: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast arrays, lists of 1D arrays, or tensors.

        Returns ``(quantiles, median)`` with shapes ``(N, H, Q)`` and ``(N, H)``.
        """
        levels = self._check_request(prediction_length, quantile_levels or self.config.quantile_levels)
        series = _extract_1d_series_list(inputs)
        horizon = int(prediction_length)
        if not series:
            return np.empty((0, horizon, len(levels))), np.empty((0, horizon))
        out = self._forecast(series, horizon, (*levels, 0.5), [freq] * len(series))
        return out[:, :, :-1], out[:, :, -1]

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
        """Forecast every series in a long-format Pandas or Polars DataFrame.

        Returns ``[id_column, timestamp_column, "predictions", "<q1>", ...]``, plus ``"target_name"``
        when ``target`` is a list. ``predictions`` is the median. Series are weighted together, so
        pass related series in one call.
        """
        if future_df is not None:
            raise NotImplementedError("Known future covariates are not supported yet; leave future_df unset.")
        pdf = _to_pandas_df(df)
        levels = self._check_request(prediction_length, quantile_levels or (0.1, 0.5, 0.9))
        multi_target = not isinstance(target, str)
        targets = list(target) if multi_target else [target]
        for col in (id_column, timestamp_column, *targets):
            if col not in pdf.columns:
                raise ValueError(f"Column {col!r} not found in input DataFrame (columns={list(pdf.columns)}).")
        horizon = int(prediction_length)
        pdf[timestamp_column] = pd.to_datetime(pdf[timestamp_column])
        groups = list(pdf.sort_values([id_column, timestamp_column]).groupby(id_column, sort=False))
        freqs = [freq or _infer_pandas_freq(g[timestamp_column]) for _, g in groups]
        frames, weights = [], []
        for col in targets if groups else []:
            values = [g[col].to_numpy(dtype=np.float64, na_value=np.nan) for _, g in groups]
            forecast = self._forecast(values, horizon, (*levels, 0.5), freqs)
            weights += self.last_weights
            for (item_id, g), item_freq, q in zip(groups, freqs, forecast, strict=True):
                last = g[timestamp_column].iloc[-1]
                row: dict[str, Any] = {
                    id_column: item_id,
                    timestamp_column: _make_future_timestamps(last, horizon, _normalize_freq(item_freq) or "D"),
                }
                if multi_target:
                    row["target_name"] = col
                row["predictions"] = q[:, -1]
                row.update({f"{lv:g}": q[:, k] for k, lv in enumerate(levels)})
                frames.append(pd.DataFrame(row))
        self.last_weights = weights
        if not frames:
            extra = ["target_name"] if multi_target else []
            cols = [id_column, timestamp_column, *extra, "predictions", *(f"{lv:g}" for lv in levels)]
            return pd.DataFrame(columns=cols)
        return pd.concat(frames, ignore_index=True)

    # ---- fev integration -----------------------------------------------------------------------

    def _predict_anchor_fev_df(
        self,
        past_df: pd.DataFrame,
        *,
        future_df: pd.DataFrame | None,
        id_col: str,
        ts_col: str,
        target_columns: list[str],
        horizon: int,
        quantile_levels: list[float],
        batch_size: int,
        min_batch_size: int,
        cross_learning: bool,
        context_length: int | None,
    ) -> pd.DataFrame:
        """Run the anchor's ``predict_df`` with OOM batch-size halving."""
        cur_bs = max(int(min_batch_size), int(batch_size))
        while True:
            try:
                if self.anchor == "chronos-3":
                    kw: dict[str, Any] = {
                        "future_df": future_df,
                        "id_column": id_col,
                        "timestamp_column": ts_col,
                        "target": target_columns,
                        "prediction_length": int(horizon),
                        "quantile_levels": quantile_levels,
                        "batch_size": cur_bs,
                        "cross_learning": cross_learning,
                    }
                    if context_length is not None:
                        kw["context_length"] = int(context_length)
                    df_out = self._anchor.predict_df(past_df, **kw)
                else:
                    df_out = self.predict_df(
                        past_df,
                        id_column=id_col,
                        timestamp_column=ts_col,
                        target=target_columns,
                        prediction_length=int(horizon),
                        quantile_levels=quantile_levels,
                    )
                if "target_name" not in df_out.columns:
                    df_out = df_out.copy()
                    df_out["target_name"] = target_columns[0]
                return df_out
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > int(min_batch_size):
                    self._free_memory()
                    cur_bs = max(int(min_batch_size), cur_bs // 2)
                    continue
                raise

    @staticmethod
    def _build_fev_val_fold(
        past_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        target_columns: list[str],
        id_col: str,
        ts_col: str,
        horizon: int,
        num_variates: int,
        eff_bs: int,
        quantile_levels: list[float],
        w_freq: str | None,
    ) -> dict[str, Any]:
        """Build a strictly causal multi-cut validation fold from window 0's history."""
        freq_str = str(w_freq or "")
        period = int(ens.freq_to_period(freq_str))
        item_groups = past_df.groupby(id_col, sort=False).indices
        item_ids_order = list(item_groups.keys())
        col_raw = {col: past_df[col].to_numpy(dtype=np.float32) for col in target_columns}
        min_len = min(len(item_groups[iid]) for iid in item_ids_order)
        h_val = min(int(horizon), max(1, min_len // 3))
        cand_ids = [iid for iid in item_ids_order if len(item_groups[iid]) >= h_val + 16]
        if not cand_ids:
            return {"H_val": 0, "n_val": 0, "n_items_orig": 0, "freq": freq_str, "period": period, "ctx": [], "y_true": []}

        n_cand = len(cand_ids)
        offsets = [1, 2, 3]
        if n_cand < 8:
            offsets = [1, 2, 3, 4, 5, 6]
        elif n_cand < 24:
            offsets = [1, 2, 3, 4]
        elif n_cand > 22:
            stride = max(1, n_cand // 22)
            cand_ids = cand_ids[::stride][:22]

        val_past_parts, val_fut_parts = [], []
        val_ctx, val_true, sel_ids, val_cuts = [], [], [], []
        fut_cols = [c for c in future_df.columns if c in past_df.columns] if future_df is not None else []

        for off in offsets:
            for iid in cand_ids:
                idx = item_groups[iid]
                length = len(idx)
                end_true = length - (off - 1) * h_val
                end_ctx = length - off * h_val
                if end_ctx < 16:
                    continue
                y_full = np.stack([col_raw[col][idx] for col in target_columns], axis=0)
                ctx_arr = y_full[:, :end_ctx][:, -ens.MAX_INPUT_LEN :]
                true_arr = y_full[:, end_ctx:end_true]
                if not np.isfinite(ctx_arr).any(axis=-1).all() or not np.isfinite(true_arr).any(axis=-1).all():
                    continue
                vid = f"{iid}" if off == 1 else f"{iid}__cut{off}"
                p_df = past_df.iloc[idx[:end_ctx]].copy()
                p_df[id_col] = vid
                val_past_parts.append(p_df)
                if future_df is not None and fut_cols:
                    f_df = past_df.iloc[idx[end_ctx:end_true]][fut_cols].copy()
                    f_df[id_col] = vid
                    val_fut_parts.append(f_df)
                val_ctx.append(ctx_arr.copy())
                val_true.append(true_arr.copy())
                sel_ids.append(vid)
                val_cuts.append(int(off))
                if len(sel_ids) >= 64:
                    break
            if len(sel_ids) >= 64:
                break

        if not sel_ids:
            return {"H_val": 0, "n_val": 0, "n_items_orig": 0, "freq": freq_str, "period": period, "ctx": [], "y_true": []}

        return {
            "H_val": int(h_val),
            "n_val": len(val_ctx),
            "n_items_orig": int(n_cand),
            "freq": freq_str,
            "period": period,
            "ctx": val_ctx,
            "y_true": val_true,
            "cut_offsets": val_cuts,
            "val_past_df": pd.concat(val_past_parts, ignore_index=True),
            "val_future_df": pd.concat(val_fut_parts, ignore_index=True) if val_fut_parts else None,
            "target_columns": list(target_columns),
            "id_col": id_col,
            "ts_col": ts_col,
            "num_variates": int(num_variates),
            "eff_bs": int(eff_bs),
            "quantile_levels": list(quantile_levels),
            "sel_ids": sel_ids,
        }

    @staticmethod
    def _pool_fev_windows_hweights(
        experts_windows: list[list[np.ndarray]],
        w_hk: np.ndarray,
        h_indices: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Pool flat per-window ``(N_rows, 9)`` expert deciles with horizon-binned CDF-mixture."""
        active_idx = [k for k in range(len(experts_windows)) if float(np.max(w_hk[:, k])) > 1e-4]
        if not active_idx:
            return [ens.enforce_monotonic(w, "fev_pool_empty") for w in experts_windows[0]]
        if len(active_idx) == 1:
            return [ens.enforce_monotonic(w, "fev_pool_single") for w in experts_windows[active_idx[0]]]
        w_sub = np.asarray(w_hk[:, active_idx], dtype=np.float64)
        w_sub = w_sub / np.maximum(np.sum(w_sub, axis=1, keepdims=True), 1e-12)
        out_windows = []
        for w_idx, h_idx in enumerate(h_indices):
            n_rows = int(h_idx.shape[0])
            if n_rows == 0:
                out_windows.append(experts_windows[active_idx[0]][w_idx].copy())
                continue
            qs_flat = np.stack(
                [ens.enforce_monotonic(experts_windows[k][w_idx], "fev_pool_in") for k in active_idx], axis=1
            ).astype(np.float64)
            w_flat = w_sub[h_idx]
            pooled = np.empty((n_rows, 9), dtype=np.float32)
            for start in range(0, n_rows, 20000):
                end = min(start + 20000, n_rows)
                pooled[start:end] = ens._cdfmix_chunk(qs_flat[start:end], w_flat[start:end])
            out_windows.append(ens.enforce_monotonic(pooled, "fev_pool_out"))
        return out_windows

    def _fev_window_to_df(self, window: Any) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str]]:
        """Convert a ``fev`` window to long-format pandas DataFrames."""
        if self.anchor == "chronos-3" and hasattr(self._anchor, "_fev_window_to_df"):
            return self._anchor._fev_window_to_df(window, as_univariate=False)
        import fev

        past_df, future_df, _ = fev.convert_input_data(window, adapter="pandas")
        if not window.known_dynamic_columns:
            future_df = None
        return past_df, future_df, list(window.target_columns)

    def predict_fev(
        self,
        task: Any,
        *,
        batch_size: int = 128,
        cross_learning: bool = True,
        context_length: int | None = None,
    ) -> tuple[list[Any], float, float]:
        """Run one fixed causal configuration on a ``fev.Task``.

        Separates per-task validation-fold evaluation and weight fitting (``training_time_s``)
        from test-window forecasting (``inference_time_s``).
        """
        import fev

        decile_levels = [round(float(q), 4) for q in ens.DECILES]
        decile_cols = [str(q) for q in decile_levels]
        ref = self.anchor_name
        horizon = int(task.horizon)
        num_variates = max(
            1,
            len(task.target_columns) + len(task.past_dynamic_columns) + len(task.known_dynamic_columns),
        )
        eff_bs = max(int(batch_size), num_variates)
        has_known_cov = bool(task.known_dynamic_columns)
        rcfg = self.config.router
        min_n_eff = int(rcfg.get("min_n_eff", 6))

        # Phase 1: validation-fold fitting on window 0's history (training_time_s)
        t_fit = time.monotonic()
        first_window = next(iter(task.iter_windows()))
        past0, future0, target_cols0 = self._fev_window_to_df(first_window)
        id_col, ts_col = first_window.id_column, first_window.timestamp_column
        w_freq = getattr(first_window, "freq", None) or getattr(task, "freq", None)
        if not w_freq:
            first_id = past0[id_col].iloc[0]
            w_freq = _infer_pandas_freq(past0.loc[past0[id_col] == first_id, ts_col])

        val_fold = self._build_fev_val_fold(
            past0, future0, target_cols0, id_col, ts_col,
            horizon, num_variates, eff_bs, decile_levels, w_freq,
        )
        names = [ref]
        w_hk = np.ones((horizon, 1), dtype=np.float64)
        extra_view_specs: dict[str, tuple[bool, int | None]] = {}

        if self.experts and min(int(val_fold["n_val"]), int(val_fold["n_items_orig"])) >= min_n_eff:
            df_val_ref = self._predict_anchor_fev_df(
                val_fold["val_past_df"],
                future_df=val_fold["val_future_df"],
                id_col=id_col,
                ts_col=ts_col,
                target_columns=val_fold["target_columns"],
                horizon=val_fold["H_val"],
                quantile_levels=decile_levels,
                batch_size=eff_bs,
                min_batch_size=num_variates,
                cross_learning=cross_learning,
                context_length=context_length,
            )
            q0v = df_val_ref[decile_cols].to_numpy(dtype=np.float32)
            dvg = df_val_ref.groupby([id_col, "target_name"], sort=False).indices
            val_preds: dict[str, list[np.ndarray]] = {
                ref: [
                    np.stack([q0v[dvg[(iid, col)]] for col in val_fold["target_columns"]], axis=0).astype(np.float32)
                    for iid in val_fold["sel_ids"]
                ]
            }
            cov_aware: set[str] = {ref}
            extra_view_families: dict[str, str] = {}
            if self.anchor == "chronos-3":
                view_candidates: list[tuple[str, str, bool, int | None]] = []
                if cross_learning:
                    view_candidates.append((f"{ref}_nocross", "C3_nocross", False, context_length))
                if (context_length is None or int(context_length) > 512) and max(a.shape[-1] for a in val_fold["ctx"]) > 512:
                    view_candidates.append((f"{ref}_ctx512", "C3_ctx512", cross_learning, 512))
                for v_name, v_fam, v_cl, v_ctx in view_candidates:
                    df_val_v = self._predict_anchor_fev_df(
                        val_fold["val_past_df"],
                        future_df=val_fold["val_future_df"],
                        id_col=id_col,
                        ts_col=ts_col,
                        target_columns=val_fold["target_columns"],
                        horizon=val_fold["H_val"],
                        quantile_levels=decile_levels,
                        batch_size=eff_bs,
                        min_batch_size=num_variates,
                        cross_learning=v_cl,
                        context_length=v_ctx,
                    )
                    qv = df_val_v[decile_cols].to_numpy(dtype=np.float32)
                    vvg = df_val_v.groupby([id_col, "target_name"], sort=False).indices
                    val_preds[v_name] = [
                        np.stack([qv[vvg[(iid, col)]] for col in val_fold["target_columns"]], axis=0).astype(np.float32)
                        for iid in val_fold["sel_ids"]
                    ]
                    cov_aware.add(v_name)
                    extra_view_families[v_name] = v_fam
                    extra_view_specs[v_name] = (v_cl, v_ctx)
            use_t0_sym = ens.safe_needs_differencing(w_freq)
            period = int(val_fold["period"])
            for g_names, load in self._expert_groups(w_freq):
                with self._eager_on_cpu():
                    predictors = load()
                    for name, predict in zip(g_names, predictors, strict=True):
                        if name not in self.experts or (name == "T0_gamma_sym" and not use_t0_sym):
                            continue
                        val_preds[name] = predict(val_fold["ctx"], val_fold["H_val"], val_preds[ref], period)
                del predictors
                self._free_memory()

            names = list(val_preds)
            families: dict[str, list[str]] = {}
            for name in names:
                fam = "C3" if name == ref else extra_view_families.get(name, _FAMILIES.get(name, "C3"))
                families.setdefault(fam, []).append(name)
            verrs = {n: ens.compute_val_sql(val_fold["ctx"], val_fold["y_true"], val_preds[n], period) for n in names}
            gates = {n: g for n, g in _LARGE_SUB_GATES.items() if n in names} or None
            _, w_hk, _, info = ens.fit_s7_eb_v2(
                val_fold, verrs, [val_preds[n] for n in names], names, families, horizon,
                ref_key=ref, sub_gates=gates, stat_names=set(_STATS), stat_max_mult=0.90,
                strict_view_names=set(), has_known_cov=has_known_cov,
                cov_blind_names=set(self.experts), cov_aware_names=cov_aware,
                min_n_eff=min_n_eff,
                t_ens_min=float(rcfg.get("fev_t_ens_min", 0.50)),
                eb_scale=float(rcfg.get("fev_eb_scale", 0.40)),
                sub_t_min=float(rcfg.get("fev_sub_t_min", 1.25)),
                use_n_items_orig=bool(rcfg.get("use_n_items_orig", True)),
                use_sql=True,
                min_anchor_w=float(rcfg.get("min_anchor_w", 0.70)),
                guard_mult=float(rcfg.get("fev_guard_mult", 1.08)),
                keep_ratio=float(rcfg.get("fev_keep_ratio", 1.35)),
            )
            logger.info("fev ensemble fit (%s): %s", getattr(task, "task_name", "?"), info)

        training_time_s = max(time.monotonic() - t_fit, 1e-6)
        self.last_weights = [{n: float(w) for n, w in zip(names, w_hk.mean(axis=0), strict=True)}]

        # Phase 2: test-window forecasting (inference_time_s)
        t_inf = time.monotonic()
        active_indices = [k for k in range(len(names)) if float(np.max(w_hk[:, k])) > 1e-4]
        if not active_indices:
            active_indices = [0]

        if active_indices == [0] and self.anchor == "chronos-3" and hasattr(self._anchor, "predict_fev"):
            cur_bs = eff_bs
            while True:
                try:
                    fev_kw: dict[str, Any] = {"batch_size": cur_bs, "cross_learning": cross_learning, "as_univariate": False}
                    if context_length is not None:
                        fev_kw["context_length"] = int(context_length)
                    predictions_per_window, _ = self._anchor.predict_fev(task, **fev_kw)
                    break
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > num_variates:
                        self._free_memory()
                        cur_bs = max(num_variates, cur_bs // 2)
                        continue
                    raise
        else:
            active_names = [names[k] for k in active_indices]
            wanted = {n for n in active_names if n != ref}
            wanted_views = [n for n in active_names if n in extra_view_specs]
            non_view_wanted = {n for n in wanted if n not in extra_view_specs}
            anchor_win_q: list[np.ndarray] = []
            view_win_q: dict[str, list[np.ndarray]] = {n: [] for n in wanted_views}
            fev_inputs: list[dict[str, Any]] = []
            fev_eval_meta: list[dict[str, Any]] = []

            for window in task.iter_windows():
                past_df, future_df, tcols = self._fev_window_to_df(window)
                w_id_col, w_ts_col = window.id_column, window.timestamp_column
                w_h = int(window.horizon)
                df0 = self._predict_anchor_fev_df(
                    past_df,
                    future_df=future_df,
                    id_col=w_id_col,
                    ts_col=w_ts_col,
                    target_columns=tcols,
                    horizon=w_h,
                    quantile_levels=decile_levels,
                    batch_size=eff_bs,
                    min_batch_size=num_variates,
                    cross_learning=cross_learning,
                    context_length=context_length,
                )
                q0 = df0[decile_cols].to_numpy(dtype=np.float32)
                df_idx_groups = df0.groupby([w_id_col, "target_name"], sort=False).indices
                anchor_win_q.append(q0)

                for v_name in wanted_views:
                    v_cl, v_ctx = extra_view_specs[v_name]
                    df_v = self._predict_anchor_fev_df(
                        past_df,
                        future_df=future_df,
                        id_col=w_id_col,
                        ts_col=w_ts_col,
                        target_columns=tcols,
                        horizon=w_h,
                        quantile_levels=decile_levels,
                        batch_size=eff_bs,
                        min_batch_size=num_variates,
                        cross_learning=v_cl,
                        context_length=v_ctx,
                    )
                    qv_raw = df_v[decile_cols].to_numpy(dtype=np.float32)
                    v_grp = df_v.groupby([w_id_col, "target_name"], sort=False).indices
                    qw = np.empty_like(q0)
                    for key_id, dst_idx in df_idx_groups.items():
                        qw[dst_idx] = qv_raw[v_grp[key_id]]
                    view_win_q[v_name].append(qw)

                item_groups = past_df.groupby(w_id_col, sort=False).indices
                item_ids_order = list(item_groups.keys())
                col_raw = {col: past_df[col].to_numpy(dtype=np.float32) for col in tcols}
                arr2d_items = [
                    np.stack([col_raw[col][item_groups[iid]][-ens.MAX_INPUT_LEN :] for col in tcols], axis=0)
                    for iid in item_ids_order
                ]
                fev_inputs.append({
                    "H": w_h,
                    "arr2d_items": arr2d_items,
                    "item_ids_order": item_ids_order,
                    "target_columns": list(tcols),
                    "df_idx_groups": {k: np.asarray(v, dtype=np.int32) for k, v in df_idx_groups.items()},
                })
                fev_eval_meta.append({
                    "df_template": df0[[w_id_col, w_ts_col, "target_name"]].copy(),
                    "horizon": w_h,
                    "target_columns": list(window.target_columns),
                })

            expert_win_q: dict[str, list[np.ndarray]] = {ref: anchor_win_q, **view_win_q}
            period = int(val_fold["period"])
            if non_view_wanted:
                for g_names, load in self._expert_groups(w_freq):
                    if not any(n in non_view_wanted for n in g_names):
                        continue
                    with self._eager_on_cpu():
                        predictors = load()
                        for name, predict in zip(g_names, predictors, strict=True):
                            if name not in non_view_wanted:
                                continue
                            out_w: list[np.ndarray] = []
                            for w_idx, w_in in enumerate(fev_inputs):
                                q0_w = anchor_win_q[w_idx]
                                item_ids, tcols, grp = w_in["item_ids_order"], w_in["target_columns"], w_in["df_idx_groups"]
                                fb_items = [np.stack([q0_w[grp[(iid, col)]] for col in tcols], axis=0) for iid in item_ids]
                                preds = predict(w_in["arr2d_items"], int(w_in["H"]), fb_items, period)
                                qw = np.empty_like(q0_w)
                                for i_idx, iid in enumerate(item_ids):
                                    for c_idx, col in enumerate(tcols):
                                        qw[grp[(iid, col)]] = preds[i_idx][c_idx]
                                out_w.append(qw.astype(np.float32))
                            expert_win_q[name] = out_w
                    del predictors
                    self._free_memory()

            h_indices: list[np.ndarray] = []
            for w_in in fev_inputs:
                w_h = int(w_in["H"])
                n_rows = int(len(w_in["item_ids_order"]) * len(w_in["target_columns"]) * w_h)
                h_idx = np.empty(n_rows, dtype=np.int64)
                arange_h = np.arange(w_h, dtype=np.int64)
                for pos in w_in["df_idx_groups"].values():
                    h_idx[pos] = arange_h
                h_indices.append(h_idx)

            pooled_windows = self._pool_fev_windows_hweights(
                [expert_win_q[n] for n in active_names],
                w_hk[:, active_indices],
                h_indices,
            )
            req_levels = [float(q) for q in task.quantile_levels]
            exact_deciles = [round(q, 4) for q in req_levels] == decile_levels
            predictions_per_window = []
            for w_meta, q_arr in zip(fev_eval_meta, pooled_windows, strict=True):
                df_v = w_meta["df_template"].copy()
                df_v["predictions"] = q_arr[:, 4]
                if exact_deciles:
                    for j, q_lvl in enumerate(req_levels):
                        df_v[str(q_lvl)] = q_arr[:, j]
                else:
                    q_mapped = _interpolate_quantiles(q_arr, req_levels)
                    for j, q_lvl in enumerate(req_levels):
                        df_v[str(q_lvl)] = q_mapped[:, j]
                predictions_per_window.append(
                    fev.utils.convert_forecast_df_to_predictions(
                        df_v,
                        horizon=w_meta["horizon"],
                        quantile_levels=req_levels,
                        target_columns=w_meta["target_columns"],
                    )
                )

        inference_time_s = max(time.monotonic() - t_inf, 1e-6)
        return predictions_per_window, training_time_s, inference_time_s


def forecast_df(
    df: Any,
    prediction_length: int = 24,
    *,
    model: str | Path = "small",
    device_map: str = "auto",
    experts: str | Sequence[str] = "core",
    **kwargs: Any,
) -> pd.DataFrame:
    """One-call wrapper around ``AionPipeline.from_pretrained(...).predict_df(...)``."""
    pipeline = AionPipeline.from_pretrained(model, device_map=device_map, experts=experts)
    return pipeline.predict_df(df, prediction_length=prediction_length, **kwargs)


__all__ = ["AionPipeline", "VALID_SIZES", "DEFAULT_QUANTILE_LEVELS", "forecast_df"]
