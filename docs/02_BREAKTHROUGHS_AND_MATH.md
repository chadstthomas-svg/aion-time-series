# 02 — Core Breakthroughs & Mathematical Foundations

> **Note:** Phase 115B and `gift97_s3` figures here are interim. The final Phase 116 numbers are in the last section of `05_BENCHMARK_RESULTS.md`.

Every major gain in **AION** came from **principled statistical/mathematical fixes** rather than brute-force fine-tuning or proprietary weights. All implementations live in [src/aion/p115_common.py](../src/aion/p115_common.py).

---

## 1. CDF-Mixture Quantile Pooling (`_cdfmix_chunk`)

Linear averaging of quantiles (Vincentization) distorts predictive CDFs and often widens/mis-centers tails when experts disagree on multimodality or skew. Instead, **AION** performs **mixture CDF inversion** over the 9 deciles $q \in \{0.1, \dots, 0.9\}$:

For $K$ experts with nonnegative simplex weights $w_1, \dots, w_K$ ($\sum_k w_k = 1$) at forecast step $h$:
$$F_{\text{mix}}(y) = \sum_{k=1}^{K} w_k F_k(y)$$
Each expert's piecewise-linear CDF $F_k(y)$ is constructed over its monotonic decile knots, and $F_{\text{mix}}^{-1}(\tau)$ is inverted for every target decile $\tau \in \{0.1, \dots, 0.9\}$. Monotonicity is strictly enforced (`enforce_monotonic`).

**Why it matters:** Preserves probabilistic sharpness and guarantees proper scoring rule (`SQL`/`WQL`/`CRPS`) improvements alongside point (`MASE`) gains.

---

## 2. Horizon-Binned Log-MASE Simplex Optimization (`fit_logmase_horizon_binned`)

Chronos-3 benchmarks aggregate task skill via **geometric mean of normalized MASE**:
$$\text{Skill} = 100 \cdot \left(1 - \exp\left(\frac{1}{N} \sum_{i=1}^{N} \log \text{MASE}_i\right)\right)$$
Optimizing raw MSE or arithmetic-mean MAE over-weights noisy high-scale series and fails to align with the official metric. AION directly solves:
$$\min_{w \in \Delta^{K-1}} \; \frac{1}{|V|} \sum_{i \in V} \log\!\left(\frac{\left|\hat{y}_i(w) - y_i\right|}{d_i} + \varepsilon\right) + \lambda \, \|w - w_{\text{prior}}\|_2^2$$
via Projected Gradient Descent (`_solve_simplex_logmase_pgd`, `_project_simplex`), regularized toward the family-balanced softmax prior `compute_family_router_v3` so correlated models in the same family cannot drown out orthogonal paradigms.

---

## 3. Effective-DOF Cluster-Aware Empirical-Bayes Gating (`fit_s7_eb_v2`)

### The Problem We Discovered in Phase 10A/10B
When a dataset has only $N_{\text{orig}} = 2$ unique series sliced into 4 overlapping validation cuts ($N_{\text{val}} = 8$), naive i.i.d. standard errors understate variance by $\sqrt{8/2} = 2\times$. On `bizitobs_application/10S/medium`, that inflated a noisy gain into a spurious $t = 2.47$ and triggered a `-49.69%` regression.

### The Mathematical Fix
1. **Cluster-aware effective degrees of freedom:**
   $$n_{\text{eff}} = \min(n_{\text{val}}, n_{\text{items\_orig}}), \qquad \text{dof\_mult} = \sqrt{\frac{\max(n_{\text{val}}, 1)}{\max(n_{\text{eff}}, 1)}}$$
   Every expert's paired log-MASE difference standard error is inflated by $\text{dof\_mult}$:
   $$t_k = \frac{\overline{\log r_{\text{ref}} - \log r_k}}{\text{SE}_k \cdot \text{dof\_mult}}$$
2. **Per-expert eligibility gates:**
   - Statistical experts (`STAT`): require $n_{\text{eff}} \ge 16$, error ratio $\le \text{stat\_max\_mult}$, $t_k \ge \max(1.5, t_{\text{sub}} - 0.5)$, and win rate $\ge 55\%$.
   - Known-covariate protection: on `fev-bench` tasks with `has_known_cov == True`, covariate-blind experts must beat the best covariate-aware anchor by at least $6\%$ (`<= 0.94 * best_cov_err`) with $t_k \ge t_{\text{sub}}$.
3. **James–Stein / Empirical-Bayes ensemble shrinkage toward the Chronos-3 anchor $e_{\text{ref}}$:**
   $$\alpha_{\text{EB}} = \begin{cases} 0 & \text{if } n_{\text{eff}} < n_{\min} \text{ or } t_{\text{ens}} \le t_{\text{ens\_min}} \\ \text{clip}\!\left(\left(1 - \frac{s_{\text{EB}}^2}{t_{\text{ens}}^2}\right) \cdot \frac{n_{\text{eff}}}{n_{\text{eff}} + 4},\; 0,\; 1\right) & \text{otherwise} \end{cases}$$
   $$w_{\text{EB}} = (1 - \alpha_{\text{EB}}) \, e_{\text{ref}} + \alpha_{\text{EB}} \, w_{\text{PGD}}$$

**Verified impact:** On `fev-bench` subdaily tasks (`Phase 115B`), `S7_v2` eliminated **5 of the 6 worst regressions** cleanly to `0.00%`:
- `LOOP_SEATTLE_5T`: `-7.70%` → **`0.00%`**
- `redset_1H`: `-2.66%` → **`0.00%`**
- `redset_15T`: `-2.60%` → **`0.00%`**
- `jena_weather_10T`: `-2.37%` → **`0.00%`**
- `ercot_1H`: `-2.15%` → **`0.00%`**

---

## 4. Strictly Causal Expanding-Window Online Stacking (`fit_s7_online_rolling`)

### The Insight
Static `first_origin_v1` validation only sees the prefix before window `0`. On multi-window rolling benchmarks (`TIME`: 96/98 multi-window, up to `W=186`; `GIFT-Eval`: 80/97 multi-window, up to `W=20`), a model that starts slightly worse before window 0 can dramatically outperform in later regimes — yet **naive multi-window pooling leaks future labels**.

### The Strictly Causal Solution
For each rolling window $w \in \{0, \dots, W-1\}$:
1. Window `w = 0` uses **exclusively** `first_origin_v1` (identical to Phase 10B).
2. An earlier window $(s, k)$ with $k < w$ is admitted into window $w$'s validation fold $F_w$ **if and only if**:
   $$\text{orig\_len}[s][w] \ge \text{orig\_len}[s][k] + H_{\text{test}}$$
3. Its ground truth $y_{s,k}$ is sliced **strictly from window $w$'s own observed input array** `rolling_histories[s][w]` (at `[orig_len[s][k] : orig_len[s][k] + H_test]`), never from benchmark labels or future windows.
4. **Geometric/strided refitting (`max_refits = 12`):** Refits occur at deterministic indices `{0, 1, 2, 4}` plus linearly spaced indices up to $W-1$. Intermediate windows reuse the most recent earlier refit weights — **100% strictly causal** and **`~15×` faster** on high-$W$ tasks like `Finland_Traffic/15T/short` ($W=186$).

### Verified Impact (Phase 115B, Zero Leakage)
Improved **every single size (10/10)** across both `GIFT-Eval` and `TIME`:
- **`GIFT-Eval`:**
  - `loop_seattle/H/short` (`W=19`): `-4.50%` → **`+5.28%`** (**`+9.78 pp`!**)
  - `solar/H/short` (`W=19`): `+48.54%` → **`+56.96%`** (**`+8.43 pp`!**)
  - `loop_seattle/5T/short` (`W=20`): `-8.65%` → **`-1.18%`** (**`+7.47 pp`!**)
  - `electricity/H/short` (`W=20`): `-12.45%` → **`-5.51%`** (**`+6.95 pp`!**)
- **`TIME`:**
  - `Crypto/D/short` (`W=9`): `-1.27%` → **`+4.56%`** (**`+5.83 pp`!**)
  - `Finland_Traffic/15T/short` (`W=186`): `-5.47%` → **`-0.17%`** (**`+5.30 pp`!**)
  - `Australia_Solar/H/short` (`W=105`): `-4.19%` → **`-1.61%`** (**`+2.59 pp`!**)

---

## 5. Flat / Nighttime-Zero Completed-Window Guard (`min_target_std = 1e-6`) — Phase 116 Breakthrough

### The Bug We Found
On `solar/10T/short` (`W=20`), static `S7_v2` kept `alpha_eb = 0.0` (`t_ens = -12.16` → `0.00%` error change). Under Phase 115B `S7_online`, **nighttime zero-variance completed windows** (`std(y) == 0`) produced degenerate tiny-denominator MASE ratios that flipped intermediate refits away from `C3`, costing:
- `mini`: **`-22.77%`**
- `small`: **`-15.00%`**
- `base`: **`-23.58%`**
- `large`: **`-16.43%`**

### The 1-Line Fix
Skip any completed window $(s, k)$ whose observed target has near-zero variance:
```python
if min_target_std > 0.0:
    yt_fin = yt[np.isfinite(yt)]
    if yt_fin.size == 0 or float(np.std(yt_fin)) <= min_target_std:
        continue
```

### Verified Impact on `gift97_s3` (24/97 Tasks, Containing `solar/10T/short`)
| Size | P115B (`S7_online`) | **P116 (`S7_online_fg`)** | **P116 (`S7_online_fg_tight`)** | Gain vs P115B |
|---|---:|---:|---:|---:|
| **tiny** | `+8.15%` | **`+8.28%`** | `+8.10%` | `+0.13%` rel |
| **mini** | `+5.57%` | `+6.38%` | **`+6.67%`** | **`+1.10%` rel** |
| **small** | `+4.38%` *(FAIL)* | `+5.31%` *(PASS)* | **`+5.37%` *(PASS)*** | **`+0.99%` rel** |
| **base** | `+4.48%` *(FAIL)* | **`+6.63%` *(PASS)*** | `+6.06%` *(PASS)* | **`+2.15%` rel** |
| **large** | `+4.56%` *(FAIL)* | `+5.06%` *(PASS)* | **`+5.65%` *(PASS)*** | **`+1.09%` rel** |

---

## 6. Frequency-Regime Routing (`is_subdaily_freq`)

Across both `fev-bench` and `GIFT-Eval`, ensembling **subdaily** tasks yields massive, consistent gains while coarse-frequency tasks drag averages down:
- **`fev-bench` (100 tasks, Phase 10B `S7_nocov`):**
  - `subdaily` (`N=46`): **`+5.93%` (`large`) to `+9.53%` (`tiny`)**
  - `weekly` (`N=14`): **`-1.31%` (`large`) to `-6.12%` (`mini`)**
  - `quarterly` (`N=4`): **`-2.56%` to `-3.49%`**
- **`GIFT-Eval` (97 tasks, Phase 10B `S7_v2`):**
  - `subdaily` (`N=67`): **`+3.00%` to `+4.05%`**
  - `monthly` (`N=5`): **`-0.13%` to `-2.39%`**

**Bonus bug caught & fixed:** Pandas raises `ValueError` on `.nanos` for non-fixed frequencies (`W-SUN`, `MS`, `QS-DEC`, `QS-OCT`), and our initial string fallback matched `"S"` inside `"W-SUN"` / `"MS"` / `"QS-*"`! Replacing it with a strict `rule_code` + regex unit match (`{"h", "H", "min", "T", "s", "S", "ms", "L", "us", "U", "ns", "N"}`) also supports Pandas 3/4 where legacy `30T`/`H`/`5T`/`10S` are rejected by `to_offset()`.

---

## 7. Sub-Size Contamination Removal (`nosub`) — Phase 116 Hypothesis

Diagnostic inspection of Phase 115B `fev-bench` revealed that after `S7_v2` killed 5 of 6 subdaily regressions, the **single remaining outlier** (`M_DENSE_1H`, **`-14.84%`**) was caused by `C3_small` grabbing **`51.3%` weight inside `AION_large`** (`w_v2 = {'C3_large': 0.154, 'C3_small': 0.513, ...}`). Meanwhile, all massive real gains came from **cross-family experts** (`kdd_cup_2022_10T`: **`+84.57%`** via `FM25=0.941`, `proenfo_gfc12`: **`+48.48%`** via `FM25=0.727`, `proenfo_gfc17`: **`+38.97%`** via `FM25=0.445 + FS=0.212`). Phase 116 removes `C3_base`/`C3_small`/`C3_lb_5050` from `large` cleanly (`nosub`).

---

## 8. Undamped OLS Detrending Bug Fix (Phase 9A-Fix)

In Phase 9A on `TIME-98`, undamped linear detrending views (`C3_*_detrend`, `T0_detrend`, `FS_detrend`) caused catastrophic trend reversals on the 26 `td == True` coarse-frequency tasks. Removing them immediately flipped:
- `Housing_Inventory/M/short`: `large` **`-22.26% → +5.61%`**, `base` **`-27.45% → 0.00%`**, `tiny` **`-15.19% → +3.74%`**.
