"""Pipeline, CLI and parity tests. Downloads Chronos-3 tiny/mini and Chronos-2 on first run."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aion import AionConfig, AionPipeline
from aion import _ensemble as ens
from aion.cli import main as cli_main
from aion.router import fit_causal_eb_weights

ROOT = Path(__file__).resolve().parent.parent
SIZES = ("tiny", "mini", "small", "base", "large")


@pytest.fixture(scope="module")
def tiny() -> AionPipeline:
    return AionPipeline.from_pretrained("tiny", device_map="cpu")


def panel(n: int = 8, length: int = 140) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    t = np.arange(length)
    return pd.concat(
        pd.DataFrame({
            "item_id": f"s{i}",
            "timestamp": pd.date_range("2026-01-01", periods=length, freq="D"),
            "target": 50 + 10 * np.sin(2 * np.pi * (t + i) / 7) + 0.1 * t + rng.normal(0, 1, length),
        })
        for i in range(n)
    )


@pytest.mark.parametrize("size", SIZES)
def test_config_picks_size_matched_anchor(size: str) -> None:
    cfg = AionConfig.from_pretrained(ROOT / "hf_release" / f"aion-{size}")
    assert cfg.anchor == f"amazon/chronos-3-{size}"


def test_sizes_give_different_forecasts(tiny: AionPipeline) -> None:
    y = panel(1)["target"].to_numpy()
    mini = AionPipeline.from_pretrained("mini", device_map="cpu", experts="anchor")
    a, _ = tiny.predict_quantiles([y], 12, freq="D")
    b, _ = mini.predict_quantiles([y], 12, freq="D")
    assert not np.allclose(a, b)


def test_few_series_return_chronos3_exactly(tiny: AionPipeline) -> None:
    y = panel(1)["target"].to_numpy(dtype=np.float32)
    q, med = tiny.predict_quantiles([y], 12, freq="D")
    direct, _ = tiny._anchor.predict_quantiles(
        [{"target": y}], prediction_length=12, quantile_levels=ens.DECILES.tolist(),
        trend_differencing=True, clip_nonnegative=True, snap_integers=True, cross_learning=False,
    )
    np.testing.assert_allclose(q[0], direct[0][0].float().numpy(), rtol=1e-5)
    np.testing.assert_allclose(med[0], q[0, :, 4])
    assert tiny.last_weights == [{"C3_tiny": 1.0}]


def test_panel_runs_the_ensemble(tiny: AionPipeline) -> None:
    out = tiny.predict_df(panel(), prediction_length=12)
    assert list(out.columns) == ["item_id", "timestamp", "predictions", "0.1", "0.5", "0.9"]
    assert len(out) == 8 * 12 and np.isfinite(out["predictions"]).all()
    assert (out["0.1"] <= out["0.5"]).all() and (out["0.5"] <= out["0.9"]).all()
    assert out["timestamp"].min() == pd.Timestamp("2026-01-01") + pd.Timedelta(days=140)
    weights = tiny.last_weights[0]
    assert set(weights) == {"C3_tiny", "C2_raw", "STAT_ridge_fourier", "STAT_damped_theta"}
    assert sum(weights.values()) == pytest.approx(1.0)


def test_better_expert_earns_weight(tiny: AionPipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    """With an anchor that is always wrong, the gate must hand weight to the experts."""
    real = tiny._predict_chronos3
    monkeypatch.setattr(tiny, "_predict_chronos3", lambda *a: [q + 30 for q in real(*a)])
    tiny.predict_df(panel(16), prediction_length=12)
    assert tiny.last_weights[0]["C3_tiny"] < 0.5


def test_nan_flat_and_legacy_freq(tiny: AionPipeline) -> None:
    y = panel(1)["target"].to_numpy().copy()
    y[[3, 40, 41]] = np.nan
    q, _ = tiny.predict_quantiles([y, np.zeros(64)], 6, (0.1, 0.5, 0.9), freq="H")
    assert q.shape == (2, 6, 3) and np.isfinite(q).all()
    np.testing.assert_allclose(q[1], 0, atol=1e-3)


def test_bad_requests_raise(tiny: AionPipeline) -> None:
    df = panel(1)
    with pytest.raises(ValueError, match="between 0.1 and 0.9"):
        tiny.predict_df(df, quantile_levels=[0.01])
    with pytest.raises(NotImplementedError):
        tiny.predict_df(df, future_df=df)
    with pytest.raises(ValueError, match="no finite values"):
        tiny.predict_quantiles([np.full(20, np.nan)], 4, freq="D")
    with pytest.raises(ValueError, match="Unknown experts"):
        AionPipeline(AionConfig(size="tiny"), device_map="cpu", experts=["nope"])


def test_cli(tmp_path: Path) -> None:
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    panel(1).to_csv(src, index=False)
    assert cli_main([str(src), "--horizon", "7", "--output", str(dst), "--model", "tiny", "--device-map", "cpu"]) == 0
    assert len(pd.read_csv(dst)) == 7


def test_shipped_ensemble_matches_benchmark_code() -> None:
    """The packaged fit and pooling must be bit-identical to the Phase 116 benchmark's."""
    stub = types.ModuleType("score_attention_publisher")
    stub.DECILES, stub.PublisherPredictor, stub.needs_differencing = ens.DECILES, object, ens.needs_differencing
    sys.modules.setdefault("score_attention_publisher", stub)
    cov = types.ModuleType("tsfm_forecast.local_covariance")
    cov.conditional = None
    sys.modules.setdefault("tsfm_forecast", types.ModuleType("tsfm_forecast"))
    sys.modules.setdefault("tsfm_forecast.local_covariance", cov)
    sys.path.insert(0, str(ROOT / "benchmarks" / "phase116"))
    bench = pytest.importorskip("p115_common")

    rng = np.random.default_rng(1)
    items = [g["target"].to_numpy(dtype=np.float32)[None] for _, g in panel(20).groupby("item_id")]
    fold = ens.build_multi_window_val_fold([(items, 12)], "D")
    names = ["C3_tiny", "B", "STAT_damped_theta"]
    noise = {"C3_tiny": 3.0, "B": 1.0, "STAT_damped_theta": 2.0}
    spread = np.linspace(-1, 1, 9, dtype=np.float32)

    def fake(truth: list[np.ndarray], sd: float) -> list[np.ndarray]:
        return [(y + rng.normal(0, sd, y.shape))[..., None].astype(np.float32) + spread for y in truth]

    val = [fake(fold["y_true"], noise[n]) for n in names]
    test = [fake([a[:, -12:] for a in items], noise[n]) for n in names]
    errs = {n: ens.compute_val_mase(fold["ctx"], fold["y_true"], v, 7) for n, v in zip(names, val, strict=True)}
    fams = {"C3": ["C3_tiny"], "B": ["B"], "STAT": ["STAT_damped_theta"]}
    kw = dict(ref_key="C3_tiny", stat_names={"STAT_damped_theta"}, stat_max_mult=0.9)
    ours = ens.fit_s7_eb_v2(fold, errs, val, names, fams, 12, **kw)
    theirs = bench.fit_s7_eb_v2(fold, errs, val, names, fams, 12, **kw)
    np.testing.assert_array_equal(ours[1], theirs[1])
    assert ours[1][:, 1].mean() > 0.3
    for a, b in zip(ens.pool_task_list_hweights(test, ours[1]), bench.pool_task_list_hweights(test, theirs[1]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_autogluon_adapter_importable() -> None:
    from aion.integrations import AionAutoGluonModel

    assert AionAutoGluonModel is not None


def test_router_flat_window_guard() -> None:
    # 8 flat-zero windows + 2 active windows -> n_eff=2 < min_n_eff=6 -> must fall back 100% to anchor!
    targets = [np.zeros(12) for _ in range(8)] + [np.arange(12, dtype=np.float64), np.arange(12, dtype=np.float64) * 2.0]
    anchor_preds = [np.full(12, 1.0) for _ in range(10)]
    # Make challenger look artificially "perfect" on flat zeros and active windows
    challenger_preds = [np.zeros(12) for _ in range(8)] + [np.arange(12, dtype=np.float64), np.arange(12, dtype=np.float64) * 2.0]
    w = fit_causal_eb_weights(
        targets,
        {"anchor": anchor_preds, "challenger": challenger_preds},
        anchor="anchor",
        min_target_std=1e-6,
        min_n_eff=6,
    )
    assert w["anchor"] == 1.0 and w["challenger"] == 0.0, f"Flat guard failed: {w}"

    # Now with 10 genuinely active windows where challenger consistently dominates -> challenger gets weight > 0
    active_t = [np.sin(np.linspace(0, 3, 12)) + i * 0.1 for i in range(10)]
    bad_anchor = [t + 0.5 for t in active_t]
    good_chall = [t + 0.05 for t in active_t]
    w2 = fit_causal_eb_weights(
        active_t,
        {"anchor": bad_anchor, "challenger": good_chall},
        anchor="anchor",
        min_target_std=1e-6,
        min_n_eff=6,
        t_ens_min=1.5,
    )
    assert w2["challenger"] > w2["anchor"], f"Expected challenger to earn higher weight, got {w2}"
    print(f"ROUTER_FLAT_GUARD_OK (flat={w}, active={w2})")
