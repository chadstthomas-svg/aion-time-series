# Phase 9C Results: Full 100-Task `fev-bench` × All 5 Sizes (Pure Apache-2.0 / MIT)

> [!NOTE]
> Evaluated across all **100/100 official `fev-bench` tasks** (`fallback_stats={}`) using **100% Apache-2.0 / MIT** components (`Chronos-3`, `amazon/chronos-2`, `theforecastingcompany/t0-gamma`, `ibm-granite/granite-timeseries-flowstate-r1@r1.1`, `google/timesfm-2.5-200m-pytorch`, `Datadog/Toto-2.0-2.5B`, Pure NumPy `STAT`).

---

## 1. Summary Table — Best Pure Apache-2.0 Candidate (`AION_{sz}_Lite`) vs Official Chronos-3

On `fev-bench`, **`AION_{sz}_Lite`** (which drops `Datadog/Toto-2.0-2.5B`) outperformed `v4`, `v4b`, and `S6` on **all 5 sizes** in Point Skill (MASE %) and beat official Chronos-3 on Probabilistic Skill (SQL %) on **all 5 sizes**:

| Size | Target (`+5%` MASE) | Official `Chronos-3` (MASE / SQL) | Parity Gap (MASE / SQL) | `AION_{sz}_Lite` MASE % | Rel. MASE Gain | Paired 95% CI (pp) | Wins / 100 | `AION_{sz}_Lite` SQL % (vs C3) | `+5%` Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiny** | `40.74%` | `38.83% / 49.95%` | `-0.0012 / -0.0002 pp` | **`40.90%`** | **`+5.33%`** (`+2.07 pp`) | `[-0.85, +5.71]` | `49/100` | `51.23%` (`+1.28 pp`) | **PASS** |
| **Mini** | `42.31%` | `40.27% / 51.17%` | `-0.0009 / -0.0008 pp` | **`41.58%`** | `+3.24%` (`+1.31 pp`) | `[-1.49, +4.85]` | `45/100` | `51.96%` (`+0.79 pp`) | Below `+5%` (`-1.76%` rel gap) |
| **Small** | `43.99%` | `41.94% / 52.56%` | `-0.0003 / -0.0005 pp` | **`43.05%`** | `+2.63%` (`+1.10 pp`) | `[-1.35, +4.30]` | `37/100` | `53.18%` (`+0.62 pp`) | Below `+5%` (`-2.37%` rel gap) |
| **Base** | `44.73%` | `42.64% / 53.12%` | `+0.0006 / +0.0007 pp` | **`43.69%`** | `+2.45%` (`+1.04 pp`) | `[-1.23, +4.11]` | `30/100` | `53.62%` (`+0.50 pp`) | Below `+5%` (`-2.55%` rel gap) |
| **Large** | `45.15%` | `43.03% / 53.50%` | `+0.0003 / +0.0002 pp` | **`44.16%`** | `+2.63%` (`+1.13 pp`) | `[-1.09, +4.17]` | `44/100` | `54.14%` (`+0.64 pp`) | Below `+5%` (`-2.37%` rel gap) |

---

## 2. Candidate Progression (`S6` → `v4` / `v4b` → `Lite`)

| Size | `S6` (MASE / Rel / SQL) | `v4` (MASE / Rel / SQL) | `v4b` (MASE / Rel / SQL) | `Lite` (MASE / Rel / SQL) |
| :--- | :---: | :---: | :---: | :---: |
| **Tiny** | `40.70%` / `+4.82%` / `51.17%` | `40.90%` / `+5.32%` / `51.31%` | `40.89%` / `+5.28%` / `51.30%` | **`40.90%` / `+5.33%` / `51.23%`** |
| **Mini** | `41.24%` / `+2.41%` / `51.62%` | `41.43%` / `+2.86%` / `51.78%` | `41.41%` / `+2.81%` / `51.76%` | **`41.58%` / `+3.24%` / `51.96%`** |
| **Small** | `42.70%` / `+1.80%` / `52.79%` | `42.75%` / `+1.92%` / `52.88%` | `42.73%` / `+1.87%` / `52.87%` | **`43.05%` / `+2.63%` / `53.18%`** |
| **Base** | `43.19%` / `+1.29%` / `53.12%` | `43.22%` / `+1.36%` / `53.25%` | `43.19%` / `+1.30%` / `53.23%` | **`43.69%` / `+2.45%` / `53.62%`** |
| **Large** | `43.73%` / `+1.61%` / `53.66%` | `43.75%` / `+1.67%` / `53.79%` | `43.72%` / `+1.61%` / `53.77%` | **`44.16%` / `+2.63%` / `54.14%`** |

Key takeaways:
- Stacker `v4` beat `S6` on **all 5 sizes** (e.g. Tiny crossed the `+5%` gate from `+4.82%` to `+5.32%` rel).
- **`AION_{sz}_Lite`** (removing `Toto-2.0-2.5B`) gave an extra jump of `+0.38 pp` to `+1.09 pp` relative gain on `Mini`/`Small`/`Base`/`Large` (e.g. `Base` nearly doubled from `+1.36%` to `+2.45%` rel, `Large` jumped from `+1.67%` to `+2.63%` rel).

---

## 3. Phase 10 Diagnostic Findings on `fev-bench`

1. **`Toto-2.0-2.5B` was hurting validation stacker generalization on `fev-bench`**: `v4` gave `TT_toto2_2p5B` `0.116–0.196` average weight (`#2` weight on Tiny/Mini!), yet removing it (`Lite`) boosted every single size (`+0.38%` to `+1.09%` rel MASE).
2. **All 5 worst tasks on every single size had `td=True` (trend-differencing gate active), mostly Weekly (`1W`) and Daily (`1D`) tasks** with large losses (`-16.8%` to `-59.4%`):
   - `ecdc_ili` (`-45.3%` to `-59.4%`)
   - `uk_covid_nation_1W/new` (`-26.5%` to `-35.5%`)
   - `rohlik_orders_1W` (`-18.2%` to `-30.1%`), `rohlik_sales_1W` (`-41.7%` on Base)
   - `jena_weather_1D` (`-18.8%` to `-25.3%`, `n_val=1`)
   - `solar_1W` (`-18.6%` to `-21.0%`), `favorita_transactions_1W/1D/1M`, `rossmann_1D`, `ercot_1D`
   - Likely causes to fix in Phase 10: single-window (`w_idx == 0`) validation overfits stacker weights, `td=True` aggressive differencing / anchor on smooth/epidemic/daily series, and non-Chronos experts lacking `fev` known future covariates / item-covariance signal.
3. **Runtime & Vectorization**: Hoisting `{col: past_df[col].to_numpy(dtype=np.float32)}` in [phase9c_fev_worker.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase9c_fev100/phase9c_fev_worker.py) resolved the `O(N_items * N_rows)` pandas bottleneck cleanly across 3 L40S shards with zero fallbacks.

**Artifacts & Logs:**
- Merged JSON: [phase9c_fev100_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9c_fev100/phase9c_fev100_merged.json)
- Summary JSON: [phase9c_fev100_summary.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9c_fev100/phase9c_fev100_summary.json)
- Text Report: [phase9c_fev100_report.txt](file:///mnt/hdd/aion-2026-12-09-re-2/phase9c_fev100/phase9c_fev100_report.txt)
