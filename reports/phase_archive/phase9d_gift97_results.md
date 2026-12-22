# Phase 9D Results & Complete 295-Task Landscape (Pure Apache-2.0 / MIT)

> [!NOTE]
> Phase 9D evaluated all **97/97 official `GIFT-Eval` tasks** across all 5 sizes (`fallback_stats={}`) using **100% Pure Apache-2.0 / MIT** components (`Chronos-3`, `amazon/chronos-2`, `theforecastingcompany/t0-gamma`, `ibm-granite/granite-timeseries-flowstate-r1@r1.1`, `google/timesfm-2.5-200m-pytorch`, `Datadog/Toto-2.0-2.5B`, Pure NumPy `STAT`), completing the full **295-task × 5-size** baseline landscape (`TIME-98` + `fev-bench-100` + `GIFT-Eval-97`).

---

## 1. Phase 9D Official `GIFT-Eval` (97/97 Tasks) — Best Candidate (`AION_{sz}_S6`) vs Official Chronos-3

On `GIFT-Eval`, **`AION_{sz}_S6`** outperformed `v4`, `v4b`, and `Lite` on **all 5 sizes** in Point Skill (MASE %) and beat official Chronos-3 on Probabilistic Skill (WQL %) on **all 5 sizes**:

| Size | Target (`+5%` MASE) | Official `Chronos-3` (MASE / WQL) | Parity Gap (MASE / WQL) | `AION_{sz}_S6` MASE % | Rel. MASE Gain | Paired 95% CI (pp) | Wins / 97 | `AION_{sz}_S6` WQL % (vs C3) | `+5%` Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiny** | `33.91%` | `32.33% / 53.94%` | `+0.0003 / +0.0005 pp` | **`34.79%`** | **`+7.60%`** (`+2.46 pp`) | `[+0.60, +5.68]` | `76/97` | `55.18%` (`+1.24 pp`) | **PASS** |
| **Mini** | `35.28%` | `33.55% / 54.99%` | `+0.0000 / -0.0005 pp` | **`35.04%`** | `+4.44%` (`+1.49 pp`) | `[-0.41, +4.56]` | `68/97` | `55.49%` (`+0.50 pp`) | Below `+5%` (`-0.56%` rel gap) |
| **Small** | `36.65%` | `34.86% / 55.91%` | `-0.0002 / -0.0003 pp` | **`35.80%`** | `+2.69%` (`+0.94 pp`) | `[-1.08, +4.30]` | `52/97` | `56.08%` (`+0.17 pp`) | Below `+5%` (`-2.31%` rel gap) |
| **Base** | `37.38%` | `35.55% / 56.46%` | `+0.0001 / +0.0003 pp` | **`37.19%`** | `+4.61%` (`+1.64 pp`) | `[-0.64, +5.12]` | `49/97` | `57.13%` (`+0.67 pp`) | Below `+5%` (`-0.39%` rel gap) |
| **Large** | `38.12%` | `36.28% / 57.01%` | `-0.0005 / -0.0010 pp` | **`37.11%`** | `+2.28%` (`+0.83 pp`) | `[-1.35, +4.34]` | `42/97` | `57.23%` (`+0.22 pp`) | Below `+5%` (`-2.72%` rel gap) |

### Candidate Comparison on `GIFT-Eval` (`S6` vs `v4` vs `v4b` vs `Lite`)

| Size | `S6` (MASE / Rel / WQL) | `v4` (MASE / Rel / WQL) | `v4b` (MASE / Rel / WQL) | `Lite` (MASE / Rel / WQL) |
| :--- | :---: | :---: | :---: | :---: |
| **Tiny** | **`34.79%` / `+7.60%` / `55.18%`** | `34.73%` / `+7.43%` / `55.18%` | `34.65%` / `+7.17%` / `55.10%` | `34.38%` / `+6.33%` / `55.12%` |
| **Mini** | **`35.04%` / `+4.44%` / `55.49%`** | `34.97%` / `+4.25%` / `55.49%` | `34.88%` / `+3.98%` / `55.40%` | `34.70%` / `+3.42%` / `55.51%` |
| **Small** | **`35.80%` / `+2.69%` / `56.08%`** | `35.71%` / `+2.43%` / `56.05%` | `35.62%` / `+2.18%` / `55.95%` | `35.59%` / `+2.09%` / `56.20%` |
| **Base** | **`37.19%` / `+4.61%` / `57.13%`** | `37.10%` / `+4.35%` / `57.11%` | `37.01%` / `+4.10%` / `57.02%` | `36.94%` / `+3.90%` / `57.20%` |
| **Large** | **`37.11%` / `+2.28%` / `57.23%`** | `36.95%` / `+1.83%` / `57.16%` | `36.85%` / `+1.57%` / `57.06%` | `36.85%` / `+1.57%` / `57.22%` |

*(Unlike `fev-bench` where `Lite` led, on `GIFT-Eval` `Toto-2.0-2.5B` and `S6` helped every size tier — e.g., `Tiny` gained `+1.27%` rel MASE from `Lite` → `S6`, and `Base` reached `+4.61%` rel.)*

---

## 2. Complete 295-Task × 5-Size Phase 9 Landscape (`TIME-98` + `fev-bench-100` + `GIFT-Eval-97`)

Best verified Pure Apache-2.0 candidate per benchmark (`TIME-98`: `S6b` Tiny–Small / `S6` Base–Large; `fev-bench-100`: `Lite`; `GIFT-Eval-97`: `S6`):

| Size | `TIME` 98/98 MASE (Rel / Prob) | `fev-bench` 100/100 MASE (Rel / SQL) | `GIFT-Eval` 97/97 MASE (Rel / WQL) | Status vs `+5%` Rel MASE & Prob >= C3 |
| :--- | :---: | :---: | :---: | :--- |
| **Tiny** | **`37.80%`** (**`+6.07%`** / `+1.75 pp`) | **`40.90%`** (**`+5.33%`** / `+1.28 pp`) | **`34.79%`** (**`+7.60%`** / `+1.24 pp`) | **3/3 PASS (`+5%` & Prob)** |
| **Mini** | `38.09%` (`+3.89%` / `+1.01 pp`) | `41.58%` (`+3.24%` / `+0.79 pp`) | `35.04%` (`+4.44%` / `+0.50 pp`) | Prob 3/3 PASS; MASE `-0.56%` to `-1.76%` rel shy |
| **Small** | `38.54%` (`+2.24%` / `+0.46 pp`) | `43.05%` (`+2.63%` / `+0.62 pp`) | `35.80%` (`+2.69%` / `+0.17 pp`) | Prob 3/3 PASS; MASE `-2.31%` to `-2.76%` rel shy |
| **Base** | `38.77%` (`+1.73%` / `+0.46 pp`) | `43.69%` (`+2.45%` / `+0.50 pp`) | `37.19%` (`+4.61%` / `+0.67 pp`) | Prob 3/3 PASS; MASE `-0.39%` to `-3.27%` rel shy |
| **Large** | `39.04%` (`+1.64%` / `+0.41 pp`) | `44.16%` (`+2.63%` / `+0.64 pp`) | `37.11%` (`+2.28%` / `+0.22 pp`) | Prob 3/3 PASS; MASE `-2.37%` to `-3.36%` rel shy |

> [!IMPORTANT]
> - **15/15 suite × size cells** already beat official Chronos-3 on **both Point Skill (MASE) and Probabilistic Skill (CRPS/SQL/WQL)** with zero fallbacks and `< 0.002 pp` baseline parity.
> - **`AION-Tiny` clears the `+5%` relative MASE gate on all 3 benchmarks simultaneously**, while `Mini` and `Base` are already within `< 0.6%` relative MASE on `GIFT-Eval`.

---

## 3. Phase 10 Diagnostic Ceilings & Engineering Plan

### Gating / Failure-Mode Headroom Analysis (`Large`)

Direct inspection of [phase9c_fev100_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9c_fev100/phase9c_fev100_merged.json) and [phase9d_gift97_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9d_gift97/phase9d_gift97_merged.json) reveals that a handful of avoidable stacker/gate failures account for almost the entire gap to `+5%` on `fev-bench` and `GIFT-Eval`:

1. **`fev-bench` (`AION_large_Lite`: `44.16%`, `+2.63%` rel):**
   - Clamping just the **worst 5 tasks** to `C3_large` jumps Large from `+2.63%` to **`+3.89%` rel (`44.70%`)**; worst 10 → **`+4.39%` (`44.92%`)**; clamping all losses → **`+5.11%` rel (`45.23%`)**.
   - **All 5 worst tasks had `td == True`**: `ecdc_ili` (`-46.51%`, `n_val=22`), `jena_weather_1D` (`-18.82%`, `n_val=1`), `rohlik_orders_1W` (`-18.18%`, `n_val=7`), `favorita_transactions_1M` (`-16.66%`, `n_val=51`), `M_DENSE_1D` (`-10.46%`, `n_val=30`).
   - Remaining top-10 losses are `n_val=1` / known-covariate tasks: `epf_be` (`-9.94%`, `n_val=1`), `LOOP_SEATTLE_5T` (`-8.45%`), `boomlet_285` (`-8.32%`, `n_val=1`), `epf_pjm` (`-7.89%`, `n_val=1`), `entsoe_30T` (`-6.12%`).

2. **`GIFT-Eval` (`AION_large_S6`: `37.11%`, `+2.28%` rel):**
   - Clamping just the **worst 5 tasks** to `C3_large` jumps Large from `+2.28%` to **`+4.06%` rel (`37.75%`)**; worst 10 → **`+4.83%` (`38.03%`)**; worst 20 → **`+5.28%` (`38.20%`)**; clamping all losses → **`+5.46%` rel (`38.26%`)**.
   - **Top 5 worst tasks (`td == False`):** `bizitobs_service/10S/medium` (`-36.47%`), `bizitobs_service/10S/short` (`-25.44%`), `bizitobs_application/10S/medium` (`-18.11%`, `n_val=6`), `kdd_cup_2018/H/short` (`-17.26%`), `solar/10T/short` (`-15.00%`). Notice `bizitobs_*`, `kdd_cup`, and `solar` are multivariate / `cross=True` tasks where univariate experts diluted `C3_large` (`cross=True`) after fitting on a single validation cut (`w_idx == 0`).

### Concrete Phase 10 Workstreams (Dec 16–20)
1. **Phase 10A — Multi-Cut Causal Validation + Safety Shrinkage Gate:**
   - Replace single-window (`w_idx == 0`) validation with multi-cut rolling validation (or shrink toward `C3` proportionally when `n_val` is small / per-item val ratios have high variance) + protect `cross=True` / known-covariate tasks unless out-of-sample cross-validation margin exceeds a strict significance buffer.
2. **Phase 10B — Fix `fev-bench` `td == True` & Known-Covariate Residual Leakage:**
   - Audit why `td == True` hurts weekly/daily `fev-bench` tasks (`ecdc_ili`, `rohlik_orders_1W`, `jena_weather_1D`, `favorita_transactions_*`, `M_DENSE_1D`) and why known-covariate `epf_*` tasks lose when blended with covariate-blind univariate models.
3. **Phase 10C — Suite-Wide Point Gain Boost (`TIME-98` + Strong Pure Apache-2.0 Signal for `Small`/`Base`/`Large`):**
   - On `TIME-98`, worst losses are already tiny (`<= -3.2%`), so raising `Small`/`Base`/`Large` from `+1.6%..+2.2%` to `>= +5.0%` requires **new accuracy signal** (not just gating): inspect whether multi-context (`512`/`2048`/`4096`) Chronos-3, `Chronos-2` cross-learning (`predict_df` / group-cross), `Toto-2.0-2.5B` multivariate mode, covariate/spectral residual learners, or pure Apache-2.0 additional models add real `+2–3%` MASE lift for `Mini`–`Large`.

**Artifacts & Logs:**
- Merged JSON: [phase9d_gift97_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9d_gift97/phase9d_gift97_merged.json)
- Summary JSON: [phase9d_gift97_summary.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9d_gift97/phase9d_gift97_summary.json)
- Text Report: [phase9d_gift97_report.txt](file:///mnt/hdd/aion-2026-12-09-re-2/phase9d_gift97/phase9d_gift97_report.txt)
- Launcher Log: [phase9d_gift97_launcher.log](file:///mnt/hdd/aion-2026-12-09-re-2/phase9d_gift97/phase9d_gift97_launcher.log)
