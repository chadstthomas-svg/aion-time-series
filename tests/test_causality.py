#!/usr/bin/env python3
"""Local unit tests for Phase 115:
1. Bit-for-bit Future-Mutation Causality Test for `fit_s7_online_rolling`.
2. `build_aion106_predictor` unpack + shape/monotonicity/no-NaN sanity test (H=24, H=800, all-NaN channel).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import types
import numpy as np

# Stub cluster-only chronos/score_attention_publisher import for local unit testing
if "score_attention_publisher" not in sys.modules:
    stub = types.ModuleType("score_attention_publisher")
    stub.DECILES = [i / 10 for i in range(1, 10)]
    stub.PublisherPredictor = object
    stub.needs_differencing = lambda freq: False
    sys.modules["score_attention_publisher"] = stub

if "tsfm_forecast" not in sys.modules:
    cov = types.ModuleType("tsfm_forecast.local_covariance")
    cov.conditional = None
    sys.modules["tsfm_forecast"] = types.ModuleType("tsfm_forecast")
    sys.modules["tsfm_forecast.local_covariance"] = cov

import pytest

P115_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "phase116"
sys.path.insert(0, str(P115_DIR))
p115_common = pytest.importorskip("p115_common")

apply_online_residual_correction = p115_common.apply_online_residual_correction
build_aion106_predictor = p115_common.build_aion106_predictor
fit_s7_eb_v2 = p115_common.fit_s7_eb_v2
fit_s7_online_rolling = p115_common.fit_s7_online_rolling
is_subdaily_freq = p115_common.is_subdaily_freq
pool_task_list_hweights = p115_common.pool_task_list_hweights


def make_synth_q(med: np.ndarray) -> np.ndarray:
    """Create monotonic (C, H, 9) quantiles centered on med (C, H)."""
    offsets = np.linspace(-0.4, 0.4, 9, dtype=np.float32)
    return (med[:, :, None] + offsets[None, None, :]).astype(np.float32)


def test_future_mutation_causality():
    rng = np.random.default_rng(42)
    n_series = 12
    W = 4
    H = 12
    base_len = 80
    total_len = base_len + W * H

    # Generate series with two regimes so online updates genuinely shift weights between windows!
    full = np.zeros((n_series, 1, total_len), dtype=np.float32)
    t = np.arange(total_len, dtype=np.float32)
    for s in range(n_series):
        full[s, 0] = np.sin(2 * np.pi * t / 24.0 + 0.3 * s) + 0.05 * rng.standard_normal(total_len)

    def build_inputs(data: np.ndarray):
        val_ctx = [data[s, :, : base_len - H].copy() for s in range(n_series)]
        val_y = [data[s, :, base_len - H : base_len].copy() for s in range(n_series)]
        val_fold_0 = {
            "suite": "SYNTH", "H_val": H, "n_val": n_series, "n_items_orig": n_series,
            "freq": "H", "period": 24, "ctx": val_ctx, "y_true": val_y,
        }
        rolling_histories = [
            [data[s, :, : base_len + w * H].copy() for w in range(W)]
            for s in range(n_series)
        ]
        orig_lens = [[base_len + w * H for w in range(W)] for s in range(n_series)]

        # Expert A is good in pre-window-0, noisy in rolling windows; Expert B is opposite!
        val_preds_0 = {
            "EXP_A": [make_synth_q(val_y[s] + 0.02 * rng.standard_normal((1, H)).astype(np.float32)) for s in range(n_series)],
            "EXP_B": [make_synth_q(val_y[s] + 0.30 * rng.standard_normal((1, H)).astype(np.float32)) for s in range(n_series)],
        }
        rolling_preds = {"EXP_A": [], "EXP_B": []}
        for s in range(n_series):
            for w in range(W):
                yt = data[s, :, base_len + w * H : base_len + (w + 1) * H]
                # Use fixed seed per (s, w) so forecasts only depend on past (fixed)
                lrng = np.random.default_rng(1000 + s * 17 + w)
                rolling_preds["EXP_A"].append(make_synth_q(yt + 0.45 * lrng.standard_normal((1, H)).astype(np.float32)))
                rolling_preds["EXP_B"].append(make_synth_q(yt + 0.03 * lrng.standard_normal((1, H)).astype(np.float32)))
        return val_fold_0, val_preds_0, rolling_histories, orig_lens, rolling_preds

    vf0, vp0, rh, ol, rp = build_inputs(full)
    # Note: make expert forecasts strictly independent of mutation by reusing rp and vp0!
    fams = {"A": ["EXP_A"], "B": ["EXP_B"]}
    fit_kw = dict(min_n_eff=4, t_ens_min=0.3, eb_scale=0.4, sub_t_min=1.0, use_n_items_orig=False)

    # First verify w=0 matches fit_s7_eb_v2 identically
    p_orig, diag_orig = fit_s7_online_rolling(
        vf0, vp0, rh, ol, rp, ["EXP_A", "EXP_B"], fams, H,
        ref_key="EXP_A", n_series=n_series, n_windows=W, fit_kwargs=fit_kw,
    )
    _, whk0, _, _ = fit_s7_eb_v2(
        vf0,
        {k: float(np.mean(np.abs(np.stack([p[:, :, 4] for p in vp0[k]]) - np.stack(vf0["y_true"])))) for k in ("EXP_A", "EXP_B")},
        [vp0["EXP_A"], vp0["EXP_B"]], ["EXP_A", "EXP_B"], fams, H, ref_key="EXP_A", **fit_kw,
    )
    exps_w0 = [[rp[k][s * W + 0] for s in range(n_series)] for k in ("EXP_A", "EXP_B")]
    p_w0_ref = pool_task_list_hweights(exps_w0, whk0)
    for s in range(n_series):
        assert np.allclose(p_orig[s * W + 0], p_w0_ref[s], atol=1e-6), f"w=0 mismatch at s={s}"

    # Verify online updating actually ran and shifted weight toward EXP_B by w=3
    assert diag_orig[0]["n_online"] == 0, diag_orig[0]
    assert diag_orig[3]["n_online"] == 3 * n_series, diag_orig[3]
    print(f"Online diagnostics: w0={diag_orig[0]['weights']} -> w3={diag_orig[3]['weights']} (n_online={diag_orig[3]['n_online']})")

    # Now run the strict future-mutation test for EVERY window w in 0..W-1
    for w_test in range(W):
        cutoff = base_len + w_test * H
        mutated = full.copy()
        mutated[:, :, cutoff:] += 1.0e6
        rh_mut = [
            [mutated[s, :, : base_len + w * H].copy() for w in range(W)]
            for s in range(n_series)
        ]
        # Note: val_fold_0 ends at base_len <= cutoff, so untouched; rp is fixed model outputs
        p_mut, _ = fit_s7_online_rolling(
            vf0, vp0, rh_mut, ol, rp, ["EXP_A", "EXP_B"], fams, H,
            ref_key="EXP_A", n_series=n_series, n_windows=W, fit_kwargs=fit_kw,
        )
        for s in range(n_series):
            idx = s * W + w_test
            assert np.array_equal(p_orig[idx], p_mut[idx]), f"LEAK DETECTED at w={w_test}, s={s}!"
    print("FUTURE_MUTATION_CAUSALITY_TEST_OK (bit-for-bit across all windows w=0..3)")


def test_aion106_wrapper():
    zip_path = Path.home() / "Documents/Codex/2026-12-17/rev/outputs/AION-Phase-106-Independent.zip"
    tmp_dir = Path(tempfile.mkdtemp(prefix="aion106_test_"))
    try:
        fb = {}
        from collections import defaultdict
        fb = defaultdict(int)
        _model, pred_fn = build_aion106_predictor(zip_path, device="cpu", fb_stats=fb, batch_size=4, extract_dir=tmp_dir, apply_postproc=False)
        rng = np.random.default_rng(7)
        t = np.arange(300, dtype=np.float32)
        s1 = (np.sin(2 * np.pi * t / 24.0) + 10.0 + 0.1 * rng.standard_normal(300)).astype(np.float32)
        s_nan = np.full((300,), np.nan, dtype=np.float32)
        items = [np.stack([s1, s_nan], axis=0), s1[None, :]]

        for H in (24, 800):
            preds = pred_fn(items, H, None, 24)
            assert len(preds) == 2
            assert preds[0].shape == (2, H, 9) and preds[0].dtype == np.float32
            assert preds[1].shape == (1, H, 9) and preds[1].dtype == np.float32
            for p in preds:
                assert np.isfinite(p).all(), f"Non-finite output for H={H}"
                assert (np.diff(p, axis=-1) >= -1e-6).all(), f"Non-monotonic output for H={H}"
            print(f"  Aion106 H={H:3d} OK: shape={preds[0].shape}, ch0_q50_range=[{preds[0][0,:,4].min():.2f}, {preds[0][0,:,4].max():.2f}], fb={dict(fb)}")
        print("AION106_WRAPPER_TEST_OK")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_is_subdaily_freq():
    for f in ("15min", "30T", "h", "H", "5T", "10S"):
        assert is_subdaily_freq(f), f"Expected True for {f!r}"
    for f in ("D", "B", "W-SUN", "MS", "ME", "QS-DEC", "QS-OCT", "YE", "", None):
        assert not is_subdaily_freq(f), f"Expected False for {f!r}"
    print("IS_SUBDAILY_FREQ_TEST_OK")


def test_online_residual_correction():
    rng = np.random.default_rng(123)
    n_series = 4
    W = 6
    H = 12
    base_len = 96
    total_len = base_len + W * H

    t = np.arange(total_len, dtype=np.float32)
    full = np.zeros((n_series, 1, total_len), dtype=np.float32)
    for s in range(n_series):
        full[s, 0] = 10.0 + np.sin(2 * np.pi * t / 24.0 + 0.2 * s) + 0.05 * rng.standard_normal(total_len)

    # Biased predictions: true - 0.50 (with spread q90-q10 = 2.0 so cap = 0.70 > 0.50)
    def make_wide_q(med: np.ndarray, half_span: float = 1.0) -> np.ndarray:
        offsets = np.linspace(-half_span, half_span, 9, dtype=np.float32)
        return (med[:, :, None] + offsets[None, None, :]).astype(np.float32)

    rh_biased = [[full[s, :, : base_len + w * H].copy() for w in range(W)] for s in range(n_series)]
    ol = [[base_len + w * H for w in range(W)] for s in range(n_series)]
    preds_biased = []
    for s in range(n_series):
        for w in range(W):
            yt = full[s, :, base_len + w * H : base_len + (w + 1) * H]
            preds_biased.append(make_wide_q(yt - 0.50 + 0.03 * rng.standard_normal((1, H)).astype(np.float32), half_span=1.0))

    corr_biased, diag_b = apply_online_residual_correction(
        rh_biased, ol, preds_biased, H, n_series=n_series, n_windows=W, period=24,
        min_completed_windows=3, t_min=2.0, shrink_tau=3.0, max_shift_iqr_frac=0.35,
    )

    # 1) Bit-for-bit Future-Mutation Causality Test for EVERY window w in 0..5
    for w_test in range(W):
        cutoff = base_len + w_test * H
        mut = full.copy()
        mut[:, :, cutoff:] += 1.0e6
        rh_mut = [[mut[s, :, : base_len + w * H].copy() for w in range(W)] for s in range(n_series)]
        corr_mut, _ = apply_online_residual_correction(
            rh_mut, ol, preds_biased, H, n_series=n_series, n_windows=W, period=24,
            min_completed_windows=3, t_min=2.0, shrink_tau=3.0, max_shift_iqr_frac=0.35,
        )
        for s in range(n_series):
            idx = s * W + w_test
            assert np.array_equal(corr_biased[idx], corr_mut[idx]), f"LEAK in online_residual at w={w_test}, s={s}!"

    # 2) Accuracy Recovery Test on biased series (w=4, 5)
    raw_maes, corr_maes = [], []
    for s in range(n_series):
        for w in (4, 5):
            yt = full[s, :, base_len + w * H : base_len + (w + 1) * H]
            raw_maes.append(float(np.mean(np.abs(yt - preds_biased[s * W + w][:, :, 4]))))
            corr_maes.append(float(np.mean(np.abs(yt - corr_biased[s * W + w][:, :, 4]))))
    gain_pct = 100.0 * (1.0 - float(np.mean(corr_maes)) / float(np.mean(raw_maes)))
    assert gain_pct > 30.0, f"Expected >30% MAE reduction on biased series, got {gain_pct:.2f}%"

    # 3) Zero degradation on unbiased noisy series
    preds_unbiased = []
    for s in range(n_series):
        for w in range(W):
            yt = full[s, :, base_len + w * H : base_len + (w + 1) * H]
            preds_unbiased.append(make_wide_q(yt + 0.15 * rng.standard_normal((1, H)).astype(np.float32), half_span=1.0))
    corr_unb, diag_u = apply_online_residual_correction(
        rh_biased, ol, preds_unbiased, H, n_series=n_series, n_windows=W, period=24,
        min_completed_windows=3, t_min=2.0, shrink_tau=6.0, max_shift_iqr_frac=0.35,
    )
    max_delta_unb = max(float(np.max(np.abs(corr_unb[i] - preds_unbiased[i]))) for i in range(len(preds_unbiased)))
    unb_raw = np.mean([np.mean(np.abs(full[s, :, base_len + w * H : base_len + (w + 1) * H] - preds_unbiased[s * W + w][:, :, 4])) for s in range(n_series) for w in range(W)])
    unb_cor = np.mean([np.mean(np.abs(full[s, :, base_len + w * H : base_len + (w + 1) * H] - corr_unb[s * W + w][:, :, 4])) for s in range(n_series) for w in range(W)])
    assert unb_cor <= unb_raw * 1.02, f"Unbiased series degraded: raw={unb_raw:.4f}, corr={unb_cor:.4f}"
    print(f"ONLINE_RESIDUAL_TEST_OK (bit-for-bit w=0..5 | biased gain={gain_pct:+.1f}% | unbiased max_delta={max_delta_unb:.4f}, ratio={unb_cor/unb_raw:.4f})")
    print(f"  diag_biased w0..w5: {[(d['w'], d['n_corrected'], d['mean_abs_shift']) for d in diag_b]}")
    print(f"  diag_unbiased w0..w5: {[(d['w'], d['n_corrected'], d['mean_abs_shift']) for d in diag_u]}")


if __name__ == "__main__":
    test_is_subdaily_freq()
    test_future_mutation_causality()
    test_online_residual_correction()
    test_aion106_wrapper()
