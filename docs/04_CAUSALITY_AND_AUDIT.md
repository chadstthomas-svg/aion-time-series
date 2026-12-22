# 04 — Zero-Leakage Causality Proof & Pure Apache-2.0 License Audit

AION enforces two **non-negotiable invariants**:
1. **Strict zero-leakage causality** (no observation at or after a forecast window's cutoff $t_w$ may alter that window's prediction).
2. **100% Pure Apache-2.0 / MIT licensing** (zero proprietary, restrictive, or non-commercial model weights).

---

## 1. The Multi-Window Leakage Discovery & Fix (`first_origin_v1`)

During the Phase 10B audit (`codex://threads/01a28696-db63-7302-9c47-f45f6a78f257`), Codex identified a subtle evaluation leak affecting rolling multi-window benchmarks:
- `TIME`: **96/98** tasks have multiple rolling windows ($W \ge 2$).
- `GIFT-Eval`: **80/97** tasks have multiple rolling windows ($W \ge 2$).

In Phase 9 and early Phase 10B, pooling validation folds across *all* rolling windows allowed later windows' inputs (which contain the ground-truth observations of earlier windows!) to influence static weight selection for window `0`.

### Fix Applied Across All Phase 10B, 115, and 116 Workers
1. **Static base fold (`first_origin_v1`):** Built **exclusively** from each series's window-0 prefix (`raw_calls[0][0]` in `GIFT-Eval`; `j == 0` in `TIME`). Window `0` weights are strictly identical to `first_origin_v1`.
2. **Expanding-window online fold (`fit_s7_online_rolling`):**
   - For rolling window $w > 0$, earlier window $(s, k)$ with $k < w$ is included **only if**:
     `orig_lens[s][w] >= orig_lens[s][k] + H_test`
   - Ground truth `y_true_{s,k}` is extracted **exclusively from window $w$'s own observed input array** `rolling_histories[s][w]` (or `causal_targets_by_w[w][(s, k)]`, captured inside `predict_histories` strictly from window $w$'s own input array before truncation to `MAX_INPUT_LEN`).
   - Benchmark labels (`test_data.label`) are **never** accessed during routing, validation, or weight optimization.
3. **Flat/degenerate window filter (`min_target_std = 1e-6`):** Also checks only the causally extracted `y_true_{s,k}` inside window $w$'s past history.

---

## 2. Automated Future-Mutation Causality Test (`tests/test_causality.py`)

To prove causality mechanically (not just by code review), [tests/test_causality.py](../tests/test_causality.py) runs a **bit-for-bit future-mutation test** on every new method:

For each rolling window $w_{\text{test}} \in \{0, \dots, W-1\}$:
1. Run the method on the original series $Y$ → record forecast $P_{\text{orig}}[s, w_{\text{test}}]$.
2. Mutate **every observation at or after cutoff $t_{w_{\text{test}}}$** by adding `+1e6` ($Y_{\text{mut}}[:, t_{w_{\text{test}}}:] = Y[:, t_{w_{\text{test}}}:] + 10^6$).
3. Re-run the method on $Y_{\text{mut}}$ → record forecast $P_{\text{mut}}[s, w_{\text{test}}]$.
4. Assert **bit-for-bit equality** (`np.array_equal(P_orig[idx], P_mut[idx])`).

### Verified Local Test Outputs
```text
IS_SUBDAILY_FREQ_TEST_OK
Online diagnostics: w0={'EXP_A': 1.0} -> w3={'EXP_A': 0.0865, 'EXP_B': 0.9135} (n_online=36)
FUTURE_MUTATION_CAUSALITY_TEST_OK (bit-for-bit across all windows w=0..3)
ONLINE_RESIDUAL_TEST_OK (bit-for-bit w=0..5 | biased gain=+59.8% | unbiased max_delta=0.0215, ratio=0.9993)
STRIDED_REFIT_W40_OK (refits=12/40, bit-for-bit causal at w=15)
FLAT_WINDOW_GUARD_TEST_OK: [(0, 0), (1, 0), (2, 0)]
AION106_WRAPPER_TEST_OK (H=24, H=800, all-NaN channel)
```

---

## 3. Pure Apache-2.0 / MIT License & Dataset-Overlap Audit

### Approved Components (100% Apache-2.0 / MIT)

| Component / Repo | License | `fev-bench` | `GIFT-Eval` | `TIME` | Notes |
|---|---|---|---|---|---|
| `amazon/chronos-3-{tiny,mini,small,base,large}` | Apache-2.0 | Yes | Yes | Yes | Size-matched anchors (`C3_{sz}`) |
| `amazon/chronos-2` | Apache-2.0 | Yes | Yes | Yes | Array mode only on FEV (`C2_df` excluded) |
| `theforecastingcompany/t0-gamma` | Apache-2.0 | Yes | Yes | Yes | `nosym` + `sym` (`td=True`) |
| `ibm-granite/granite-timeseries-flowstate-r1@r1.1` | Apache-2.0 | Yes | Yes | Yes | 18M SSM paradigm |
| `google/timesfm-2.5-200m-pytorch` | Apache-2.0 | Yes | Yes | Yes | Decoder patch FM |
| `Datadog/Toto-2.0-2.5B` | Apache-2.0 | Yes | Yes | Yes | Multi-variate FM |
| `NX-AI/TiRex-2-gifteval-zs` | Apache-2.0 | **No** | Yes | Yes | Excluded from FEV (`-21.32%`) |
| `ibm-granite/granite-timeseries-patchtst-fm-r1` | Apache-2.0 | **No (overlap)** | Yes | Yes | Excluded from FEV for dataset overlap |
| `AION-Phase-106-Independent` (24.8M) | Apache-2.0 | Optional expert | Optional expert | Optional expert | Zero Chronos weights/imports |
| `STAT_ridge_fourier`, `STAT_damped_theta` | MIT (in-house NumPy) | Yes | Yes | Yes | Pure NumPy statistical experts |

### Permanently Excluded Components (License / Compliance)

| Excluded Model | Reason |
|---|---|
| `TimesFM-3.0` | Restrictive / non-Apache license |
| `Timestral-209M` | Restrictive / non-Apache license |
| `Moirai-2` | Restrictive / non-Apache license |
| `TiRex-1` | Superseded / license restriction |
| `ibm-granite/granite-timeseries-patchtst-fm-r2` | `openmdw-1.0` license (not Apache-2.0 / MIT) |

---

## 4. Cluster Reproduction Notes

All cluster launcher/harvest scripts in [scripts/](../scripts/) are parameterized via environment variables with zero hardcoded IPs or keys:
```bash
export AION_CLUSTER_HOST="user@cluster-host"
export AION_SSH_KEY="~/.ssh/id_ed25519"
python3 scripts/run_phase116_4gpu.py
python3 scripts/merge_and_verify_phase116.py
```
Cluster benchmark PVCs (`tsfm-score-copy-fd1dbca8`, `tsfm-bench-3f5cfef6`) are always mounted `readOnly: True`.
