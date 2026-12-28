"""Unit tests for AionPipeline.predict_fev (fast path, ensemble path, covariates, timings)."""

from __future__ import annotations

from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pytest

fev = pytest.importorskip("fev")

from aion import AionConfig, AionPipeline
from aion import _ensemble as ens

ROOT = Path(__file__).resolve().parent.parent


class _FakeAnchor:
    """Minimal Chronos-3-like anchor stub supporting predict_df and predict_fev."""

    def __init__(self, bias: float = 0.0) -> None:
        self.bias = bias
        self.fev_called = 0
        self.df_calls: list[dict] = []

    def _fev_window_to_df(self, window, as_univariate: bool = False):
        past_df, future_df, _ = fev.convert_input_data(window, adapter="pandas")
        if not window.known_dynamic_columns:
            future_df = None
        return past_df, future_df, list(window.target_columns)

    def predict_df(
        self,
        past_df: pd.DataFrame,
        *,
        future_df: pd.DataFrame | None = None,
        id_column: str = "id",
        timestamp_column: str = "timestamp",
        target: list[str] | str = "target",
        prediction_length: int = 4,
        quantile_levels: list[float] | None = None,
        batch_size: int = 128,
        cross_learning: bool = True,
        context_length: int | None = None,
    ) -> pd.DataFrame:
        targets = [target] if isinstance(target, str) else list(target)
        levels = list(quantile_levels or ens.DECILES.tolist())
        self.df_calls.append({
            "has_future": future_df is not None,
            "n_targets": len(targets),
            "horizon": prediction_length,
            "cross_learning": cross_learning,
            "context_length": context_length,
        })
        rows = []
        for item_id, g in past_df.groupby(id_column, sort=False):
            last_ts = pd.to_datetime(g[timestamp_column].iloc[-1])
            f_ts = pd.date_range(last_ts + pd.Timedelta(days=1), periods=prediction_length, freq="D")
            for col in targets:
                last_val = float(g[col].iloc[-1]) + self.bias
                frame = pd.DataFrame({id_column: item_id, timestamp_column: f_ts, "target_name": col})
                frame["predictions"] = last_val
                for j, q in enumerate(levels):
                    frame[str(q)] = last_val + (j - 4) * 0.25
                rows.append(frame)
        return pd.concat(rows, ignore_index=True)

    def predict_fev(self, task, batch_size: int = 128, cross_learning: bool = True, as_univariate: bool = False, **kw):
        self.fev_called += 1
        preds = []
        for w in task.iter_windows():
            past_df, fut_df, tcols = self._fev_window_to_df(w, as_univariate=as_univariate)
            df = self.predict_df(
                past_df,
                future_df=fut_df,
                id_column=w.id_column,
                timestamp_column=w.timestamp_column,
                target=tcols,
                prediction_length=w.horizon,
                quantile_levels=list(task.quantile_levels),
                batch_size=batch_size,
                cross_learning=cross_learning,
            )
            preds.append(
                fev.utils.convert_forecast_df_to_predictions(
                    df, horizon=w.horizon, quantile_levels=list(task.quantile_levels), target_columns=tcols
                )
            )
        return preds, 0.01


def _make_fake_task(tmp_path: Path, multivariate: bool = False, with_known_cov: bool = False, n_items: int = 10) -> fev.Task:
    rng = np.random.default_rng(7)
    length = 60
    ts = pd.date_range("2025-01-01", periods=length, freq="D").tolist()
    records = []
    for i in range(n_items):
        t = np.arange(length, dtype=np.float64)
        rec = {
            "id": f"item_{i}",
            "timestamp": ts,
            "y1": (20.0 + 3.0 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.1, length)).tolist(),
        }
        if multivariate:
            rec["y2"] = (50.0 + 2.0 * np.cos(2 * np.pi * t / 7) + rng.normal(0, 0.1, length)).tolist()
        if with_known_cov:
            rec["cov"] = (np.sin(2 * np.pi * t / 7)).tolist()
        records.append(rec)
    ds = datasets.Dataset.from_list(records)
    p = tmp_path / f"ds_{int(multivariate)}_{int(with_known_cov)}.parquet"
    ds.to_parquet(str(p))
    return fev.Task(
        dataset_path=str(p),
        horizon=6,
        num_windows=2,
        target=["y1", "y2"] if multivariate else "y1",
        known_dynamic_columns=["cov"] if with_known_cov else [],
        seasonality=7,
        eval_metric="SQL",
        extra_metrics=["MASE"],
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    )


def _make_pipeline(size: str, experts: list[str], bias: float = 0.0) -> AionPipeline:
    cfg = AionConfig(size=size, experts=experts)
    pipe = object.__new__(AionPipeline)
    pipe.config = cfg
    pipe.device = "cpu"
    pipe.cross_learning = True
    pipe.anchor = "chronos-3"
    pipe.experts = list(experts)
    pipe.anchor_name = f"C3_{size}"
    pipe.active_experts = [pipe.anchor_name, *pipe.experts]
    pipe.last_weights = []
    pipe._anchor = _FakeAnchor(bias=bias)
    return pipe


def test_config_clean_pool_has_zero_overlap_experts() -> None:
    forbidden = {"FS_flowstate_18M", "FM25_timesfm25", "PTFM_r1"}
    for sz in ("tiny", "mini", "small", "base", "large"):
        cfg = AionConfig.from_pretrained(ROOT / "hf_release" / f"aion-{sz}")
        assert forbidden.isdisjoint(cfg.experts), f"{sz} contains overlap expert: {cfg.experts}"
        assert cfg.schema_version == "1.1"


def test_predict_fev_fast_path_single_anchor(tmp_path: Path) -> None:
    task = _make_fake_task(tmp_path, multivariate=False, with_known_cov=False, n_items=3)
    pipe = _make_pipeline("tiny", ["STAT_ridge_fourier", "STAT_damped_theta"])
    preds, train_s, inf_s = pipe.predict_fev(task, batch_size=16)
    assert len(preds) == 2 and train_s > 0.0 and inf_s > 0.0
    assert pipe._anchor.fev_called == 1
    assert pipe.last_weights == [{"C3_tiny": 1.0}]
    summary = task.evaluation_summary(preds, "aion-tiny", training_time_s=train_s, inference_time_s=inf_s)
    assert np.isfinite(summary["SQL"]) and np.isfinite(summary["MASE"])


def test_predict_fev_ensemble_path_multivariate_with_cov(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib

    # STAT challengers require n_eff >= 16 in fit_s7_eb_v2.
    task = _make_fake_task(tmp_path, multivariate=True, with_known_cov=True, n_items=20)
    # Large anchor bias ensures the statistical challenger earns weight and triggers the ensemble CDF-pool path.
    pipe = _make_pipeline("large", ["STAT_ridge_fourier", "STAT_damped_theta"], bias=40.0)
    monkeypatch.setattr(pipe, "_eager_on_cpu", lambda: contextlib.nullcontext())
    preds, train_s, inf_s = pipe.predict_fev(task, batch_size=16)
    assert len(preds) == 2 and train_s > 0.0 and inf_s > 0.0
    assert pipe._anchor.fev_called == 0
    assert any(c["has_future"] for c in pipe._anchor.df_calls)
    assert any(c["has_future"] and c["cross_learning"] is False for c in pipe._anchor.df_calls)
    assert "C3_large_nocross" in pipe.last_weights[0]
    assert pipe.last_weights[0]["C3_large"] < 1.0
    assert sum(pipe.last_weights[0].values()) == pytest.approx(1.0)
    summary = task.evaluation_summary(preds, "aion-large", training_time_s=train_s, inference_time_s=inf_s)
    assert np.isfinite(summary["SQL"]) and np.isfinite(summary["MASE"])


def test_sql_scoring_anchor_floor_and_multicut_consistency() -> None:
    rng = np.random.default_rng(42)
    n_items, H = 30, 8
    ctx = [np.zeros((1, 40), dtype=np.float32) + np.linspace(0.0, 2.0, 40, dtype=np.float32) for _ in range(n_items)]
    # Reference is accurate; challenger1 has exact same median but terrible tail calibration;
    # challenger2 is well-calibrated across all 9 deciles.
    y_true = [rng.normal(2.0, 0.5, size=(1, H)).astype(np.float32) for _ in range(n_items)]
    offsets = [(i % 3) + 1 for i in range(n_items)]
    q_good_spread = (ens.Z_DECILES * 0.5).astype(np.float32)
    q_bad_spread = (ens.Z_DECILES * 12.0).astype(np.float32)
    ref_q = [np.broadcast_to((2.0 + q_good_spread[None, :] + 1.0)[None, :, :], (1, H, 9)).copy() for _ in range(n_items)]
    bad_tail_q = [np.broadcast_to((2.0 + q_bad_spread[None, :] + 1.0)[None, :, :], (1, H, 9)).copy() for _ in range(n_items)]
    good_q = [np.broadcast_to((2.0 + q_good_spread[None, :])[None, :, :], (1, H, 9)).copy() for _ in range(n_items)]

    val_fold = {"H_val": H, "n_val": n_items, "n_items_orig": n_items, "period": 7, "ctx": ctx, "y_true": y_true, "cut_offsets": offsets}
    s_ref = ens.compute_val_sql(ctx, y_true, ref_q, 7)
    s_bad = ens.compute_val_sql(ctx, y_true, bad_tail_q, 7)
    s_good = ens.compute_val_sql(ctx, y_true, good_q, 7)
    assert s_good is not None and s_ref is not None and s_bad is not None
    assert s_good < s_ref < s_bad

    # Anchor floor keeps ref >= 0.60 even when good_q strictly dominates across all 3 cuts.
    names = ["C3_base", "bad_tail", "good"]
    fams = {"C3": ["C3_base"], "B": ["bad_tail"], "G": ["good"]}
    verrs = {"C3_base": s_ref, "bad_tail": s_bad, "good": s_good}
    w_glob, w_hk, _, info = ens.fit_s7_eb_v2(
        val_fold, verrs, [ref_q, bad_tail_q, good_q], names, fams, H,
        ref_key="C3_base", use_sql=True, min_anchor_w=0.60,
        t_ens_min=0.50, eb_scale=0.40, sub_t_min=1.25, guard_mult=1.08, keep_ratio=1.35,
    )
    assert w_glob[0] >= 0.60 - 1e-9
    assert np.all(w_hk[:, 0] >= 0.60 - 1e-9)
    assert info["cut_pass"] is True
    assert info["alpha_eb"] <= 0.40 + 1e-9

    # Multi-cut inconsistency gate: identical medians (so mase_d == 0), challenger crushes cut 1 tails
    # but has slightly miscalibrated tails on cuts 2 & 3 -> cut_pass is False and alpha_eb == 0.
    y_inc = [np.full((1, H), 2.0, dtype=np.float32) for _ in range(n_items)]
    q_wide = (ens.Z_DECILES * 6.0).astype(np.float32)
    q_slight = (ens.Z_DECILES * 0.8).astype(np.float32)
    ref_inc, chal_inc = [], []
    for off in offsets:
        if off == 1:
            ref_inc.append(np.broadcast_to((2.0 + q_wide[None, :])[None, :, :], (1, H, 9)).copy())
            chal_inc.append(np.broadcast_to((2.0 + q_good_spread[None, :])[None, :, :], (1, H, 9)).copy())
        else:
            ref_inc.append(np.broadcast_to((2.0 + q_good_spread[None, :])[None, :, :], (1, H, 9)).copy())
            chal_inc.append(np.broadcast_to((2.0 + q_slight[None, :])[None, :, :], (1, H, 9)).copy())
    vf_inc = {**val_fold, "y_true": y_inc}
    verrs_inc = {
        "C3_base": ens.compute_val_sql(ctx, y_inc, ref_inc, 7),
        "chal": ens.compute_val_sql(ctx, y_inc, chal_inc, 7),
    }
    w_inc, _, _, info_inc = ens.fit_s7_eb_v2(
        vf_inc, verrs_inc, [ref_inc, chal_inc], ["C3_base", "chal"], {"C3": ["C3_base"], "C": ["chal"]}, H,
        ref_key="C3_base", use_sql=True, min_anchor_w=0.60,
        t_ens_min=0.50, eb_scale=0.40, sub_t_min=1.25, guard_mult=1.08, keep_ratio=1.35,
    )
    assert info_inc["cut_pass"] is False
    assert info_inc["alpha_eb"] == 0.0
    assert w_inc[0] == pytest.approx(1.0)

    # Low-frequency strict consistency: 2/3 cuts improve (1/3 loses) -> passes on hourly ("h"),
    # rejected on weekly ("W-FRI") to block single-season/holiday blow-ups like solar_1W.
    ref_23, chal_23 = [], []
    for off in offsets:
        if off in (1, 2):
            ref_23.append(np.broadcast_to((2.0 + q_wide[None, :])[None, :, :], (1, H, 9)).copy())
            chal_23.append(np.broadcast_to((2.0 + q_good_spread[None, :])[None, :, :], (1, H, 9)).copy())
        else:
            ref_23.append(np.broadcast_to((2.0 + q_good_spread[None, :])[None, :, :], (1, H, 9)).copy())
            chal_23.append(np.broadcast_to((2.0 + q_slight[None, :])[None, :, :], (1, H, 9)).copy())
    verrs_23 = {
        "C3_base": ens.compute_val_sql(ctx, y_inc, ref_23, 7),
        "chal": ens.compute_val_sql(ctx, y_inc, chal_23, 7),
    }
    _, _, _, info_h = ens.fit_s7_eb_v2(
        {**vf_inc, "freq": "h"}, verrs_23, [ref_23, chal_23], ["C3_base", "chal"], {"C3": ["C3_base"], "C": ["chal"]}, H,
        ref_key="C3_base", use_sql=True, min_anchor_w=0.60,
        t_ens_min=0.50, eb_scale=0.40, sub_t_min=1.25, guard_mult=1.08, keep_ratio=1.35,
    )
    w_w, _, _, info_w = ens.fit_s7_eb_v2(
        {**vf_inc, "freq": "W-FRI"}, verrs_23, [ref_23, chal_23], ["C3_base", "chal"], {"C3": ["C3_base"], "C": ["chal"]}, H,
        ref_key="C3_base", use_sql=True, min_anchor_w=0.60,
        t_ens_min=0.50, eb_scale=0.40, sub_t_min=1.25, guard_mult=1.08, keep_ratio=1.35,
    )
    assert info_h["cut_pass"] is True and info_h["alpha_eb"] > 0.0
    assert info_w["cut_pass"] is False and info_w["alpha_eb"] == 0.0 and w_w[0] == pytest.approx(1.0)


def test_build_fev_val_fold_uses_three_cuts_when_large_n_cand(tmp_path: Path) -> None:
    task = _make_fake_task(tmp_path, multivariate=False, with_known_cov=False, n_items=40)
    w = next(iter(task.iter_windows()))
    past_df, fut_df, _ = fev.convert_input_data(w, adapter="pandas")
    vf = AionPipeline._build_fev_val_fold(
        past_df, fut_df, list(w.target_columns), w.id_column, w.timestamp_column,
        int(w.horizon), 1, 16, list(task.quantile_levels), "D",
    )
    assert vf["n_items_orig"] == 40
    assert sorted(set(vf["cut_offsets"])) == [1, 2, 3]
    assert len(vf["cut_offsets"]) == vf["n_val"] <= 64
