#!/usr/bin/env python3
"""End-to-end UX, config, CLI, and causal router unit tests for aion-forecast."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from aion import AionConfig, AionPipeline, forecast_df
from aion.cli import main as cli_main
from aion.router import fit_causal_eb_weights

REPO_ROOT = Path(__file__).resolve().parent.parent
SIZES = ("tiny", "mini", "small", "base", "large")


def test_load_all_hf_configs() -> None:
    for sz in SIZES:
        cfg_dir = REPO_ROOT / "hf_release" / f"aion-{sz}"
        cfg = AionConfig.from_pretrained(cfg_dir)
        assert cfg.model_type == "aion"
        assert cfg.size == sz
        assert cfg.license == "apache-2.0"
        assert float(cfg.router["min_target_std"]) == 1e-6
    print("HF_CONFIGS_LOAD_OK (5/5 sizes)")


def test_predict_df_multiseries_nan_and_flat() -> None:
    dates = pd.date_range("2026-01-01", periods=64, freq="D")
    s1 = 100.0 + 10.0 * np.sin(np.arange(64) * 2.0 * np.pi / 7.0) + np.arange(64) * 0.2
    s1[10] = np.nan
    s1[25] = np.nan
    s2 = np.zeros(64, dtype=np.float64)  # flat-zero series

    df = pd.concat(
        [
            pd.DataFrame({"item_id": "series_a", "timestamp": dates, "target": s1}),
            pd.DataFrame({"item_id": "series_flat", "timestamp": dates, "target": s2}),
        ],
        ignore_index=True,
    )
    pipe = AionPipeline.from_pretrained(REPO_ROOT / "hf_release" / "aion-small")
    out = pipe.predict_df(df, prediction_length=12, quantile_levels=(0.1, 0.5, 0.9))

    assert list(out.columns) == ["item_id", "timestamp", "predictions", "0.1", "0.5", "0.9"]
    assert len(out) == 24
    assert np.all(np.isfinite(out[["predictions", "0.1", "0.5", "0.9"]].to_numpy()))
    assert np.all(out["0.1"].to_numpy() <= out["0.5"].to_numpy())
    assert np.all(out["0.5"].to_numpy() <= out["0.9"].to_numpy())
    assert out[out["item_id"] == "series_a"]["timestamp"].min() == dates[-1] + pd.Timedelta(days=1)
    assert np.allclose(out[out["item_id"] == "series_flat"]["predictions"].to_numpy(), 0.0)

    # Also test one-call convenience helper
    out2 = forecast_df(df, prediction_length=6, model="tiny")
    assert len(out2) == 12
    print("PREDICT_DF_MULTISERIES_OK")


def test_predict_quantiles_numpy() -> None:
    rng = np.random.default_rng(42)
    arr = np.cumsum(rng.normal(0.0, 1.0, size=(3, 48)), axis=1) + 20.0
    pipe = AionPipeline.from_pretrained("mini")
    q, mean = pipe.predict_quantiles(arr, prediction_length=10, quantile_levels=(0.1, 0.5, 0.9), freq="H")
    assert q.shape == (3, 10, 3)
    assert mean.shape == (3, 10)
    assert np.all(np.isfinite(q)) and np.all(np.isfinite(mean))
    assert np.all(np.diff(q, axis=-1) >= 0.0)
    print("PREDICT_QUANTILES_NUMPY_OK")


def test_cli_end_to_end() -> None:
    dates = pd.date_range("2026-03-01", periods=32, freq="D")
    df = pd.DataFrame({"item_id": "x", "timestamp": dates, "target": np.linspace(1.0, 10.0, 32)})
    with tempfile.TemporaryDirectory() as td:
        in_csv = Path(td) / "input.csv"
        out_csv = Path(td) / "output.csv"
        df.to_csv(in_csv, index=False)
        rc = cli_main([str(in_csv), "--horizon", "7", "--output", str(out_csv), "--model", "tiny"])
        assert rc == 0
        res = pd.read_csv(out_csv)
        assert len(res) == 7
        assert list(res.columns) == ["item_id", "timestamp", "predictions", "0.1", "0.5", "0.9"]
    print("CLI_END_TO_END_OK")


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


def main() -> None:
    test_load_all_hf_configs()
    test_predict_df_multiseries_nan_and_flat()
    test_predict_quantiles_numpy()
    test_cli_end_to_end()
    test_router_flat_window_guard()
    print("ALL_PIPELINE_UX_TESTS_PASSED")


if __name__ == "__main__":
    main()
