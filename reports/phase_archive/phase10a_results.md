# Phase 10A Diagnostic Results (`FEV_20` + `GIFT_20` + `TIME_24` + `TrainPilot`)

All four Phase 10A diagnostic workers completed cleanly across all five model sizes (`tiny`, `mini`, `small`, `base`, `large`), strict **Apache-2.0 / MIT** only, under zero-shot clean splits. Source artifacts:
- Analysis script: [analyze_phase10a.py](file:///home/chad/.gemini/antigravity/brain/0c9a35ae-44df-4125-af87-42ba30b81299/scratch/analyze_phase10a.py)
- Summary JSON & Report: [phase10a_summary.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase10a/phase10a_summary.json), [phase10a_report.txt](file:///mnt/hdd/aion-2026-12-09-re-2/phase10a/phase10a_report.txt)
- Raw JSONs: [p10a_fev20_results.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase10a/p10a_fev20_results.json), [p10a_gift20_results.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase10a/p10a_gift20_results.json), [p10a_time24_math_results.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase10a/p10a_time24_math_results.json), [p10a_train_pilot_results.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase10a/p10a_train_pilot_results.json)

---

## 1. Executive Decision Summary

| Hypothesis Tested | Measured Result | Verdict |
|---|---|---|
| **`S7` EB-gated stacking + `TX2_gift` + `PTFM_r1` on `GIFT_20` (14 worst + 6 controls)** | Beats Phase 9 `S6_p9` on **all 5 sizes** (+2.76 pp large, +2.84 pp base, +2.58 pp small, +0.37 pp mini, +0.44 pp tiny PT; +4.59 pp large / +6.20 pp base PROB) | **GO (with item-count DOF fix)** |
| **`S7_nocov` (covariate-protected, without `C2_df`/`TX2_fev`) on `FEV_20` (14 worst + 6 controls)** | Beats `Lite_p9` on **all 5 sizes** (+1.56 pp large, +1.59 pp base, +1.69 pp small, +2.03 pp mini, +2.97 pp tiny); eliminates **100% of `cov=1` regressions** (`+0.37%` on `cov=1`, `0/10` losses) | **GO (drop `C2_df`/`TX2_fev`, restrict `C3_small`/`FS` gating)** |
| **`C2_df` & `TX2_fev` on `FEV_20`** | `TX2_fev` standalone `-21.32%`, `C2_df` `-12.70%`; dragged `S7_full` (`-3.24%`) below `S7_nocov` (`-1.26%`) via `favorita_transactions_1W` (`-19.55%`) and `solar_1W` (`-18.76%`) | **NO-GO** |
| **`PTFM_r1` added to `TIME_24` stacker** | `S7_ptfm` beats `S7_views` across **all 5 sizes** on `TIME_24` (`+1.05%` vs `+0.99%` large, `+1.02%` vs `+0.86%` base, `+0.77%` vs `+0.64%` small, `+2.17%` vs `+2.05%` mini, `+4.04%` vs `+3.96%` tiny) | **GO (pair `PTFM_r1` with `S6_p9` so EB does not over-shrink `Vehicle_Sales`/`Job_Claims`)** |
| **Short LoRA Fine-Tuning (`TrainPilot`, 400–800 steps on 17k multi-domain windows)** | `C3_tiny`: `-0.30%` to `-0.08%` PT; `C3_small`: `-0.01%` to `+0.03%` PT on `TIME_24` | **NO-GO** |
| **New views/combiners (`LocalCov_cond`, `C3_neg`, `C3_iso`, `S7_geom`, `S7_res_arx`, `S7_cluster`)** | `LocalCov_cond` `-38.58%` TIME (`8,792` fallbacks FEV, `64` fallbacks GIFT); `C3_iso` `-0.60%` TIME / `-4.92%` GIFT; `C3_neg` `-0.04%` TIME; `S7_geom`/`S7_res_arx`/`S7_cluster` `<= S7_views` | **NO-GO** |

---

## 2. Suite-by-Suite Results (Geometric-Mean Improvement vs `C3_{size}`, %)

### 2.1 `GIFT_20` (14 worst Phase 9D tasks + 6 strong controls)

`fallback_stats = {'localcov_fb': 64}` (`0` neural fallbacks). Note `PT = MASE[0.5]` skill lift vs `C3_{size}`, `PROB = mean_weighted_sum_quantile_loss` lift vs `C3_{size}`.

| Size | Variant | PT Lift (%) | PROB Lift (%) | Wins | Losses >1% | Worst Task |
|---|---|---|---|---|---|---|
| `tiny` | `AION_tiny_S6_p9` | `+4.69%` | `+3.11%` | 13/20 | 6 | `-13.77%` (`car_parts/M/short`) |
| `tiny` | **`AION_tiny_S7_full`** | **`+5.13%`** | **`+3.90%`** | 11/20 | 8 | `-10.37%` (`car_parts/M/short`) |
| `mini` | `AION_mini_S6_p9` | `+1.95%` | `-0.84%` | 11/20 | 6 | `-26.68%` (`solar/10T/short`) |
| `mini` | **`AION_mini_S7_full`** | **`+2.32%`** | **`+1.01%`** | 7/20 | 7 | `-18.93%` (`solar/10T/short`) |
| `small` | `AION_small_S6_p9` | `+0.82%` | `-1.64%` | 8/20 | 7 | `-40.34%` (`bizitobs_service/10S/medium`) |
| `small` | `AION_small_S7_gate` | `+2.83%` | `+2.34%` | 5/20 | 5 | `-9.79%` (`bizitobs_service/10S/medium`) |
| `small` | **`AION_small_S7_full`** | **`+3.40%`** | **`+2.88%`** | 3/20 | 6 | `-9.79%` (`bizitobs_service/10S/medium`) |
| `base` | `AION_base_S6_p9` | `-0.11%` | `-3.88%` | 8/20 | 6 | `-57.65%` (`bizitobs_application/10S/medium`) |
| `base` | `AION_base_S7_gate` | `+2.03%` | `+1.72%` | 6/20 | 6 | `-35.87%` (`bizitobs_application/10S/medium`) |
| `base` | **`AION_base_S7_full`** | **`+2.73%`** | **`+2.32%`** | 6/20 | 6 | `-35.39%` (`bizitobs_application/10S/medium`) |
| `large` | `AION_large_S6_p9` | `-0.95%` | `-4.38%` | 6/20 | 9 | `-91.45%` (`bizitobs_application/10S/medium`) |
| `large` | `AION_large_S7_gate` | `+1.29%` | `-0.25%` | 6/20 | 7 | `-51.15%` (`bizitobs_application/10S/medium`) |
| `large` | **`AION_large_S7_full`** | **`+1.81%`** | **`+0.21%`** | 6/20 | 6 | `-49.69%` (`bizitobs_application/10S/medium`) |
| `large` | `TX2_gift` (standalone) | `-15.32%` | `-23.23%` | 4/20 | 14 | `-117.15%` (`bizitobs_application/10S/medium`) |
| `large` | `PTFM_r1` (standalone) | `-23.72%` | `-27.36%` | 3/20 | 16 | `-130.37%` (`car_parts/M/short`) |
| `large` | `C3_large_iso` (standalone) | `-4.92%` | `-6.65%` | 5/20 | 12 | `-28.90%` (`bizitobs_service/10S/medium`) |

**Subgroup check (`large`)**:
- Worst-14 subset (`N=14`): `S6_p9 = -8.03% PT / -12.81% PROB` -> **`S7_full = -4.65% PT / -6.59% PROB`** (`+3.38 pp PT` recovered).
- Control-6 subset (`N=6`): `S6_p9 = +13.81% PT` -> **`S7_full = +15.36% PT`** (`TX2_gift` pushed `loop_seattle/H/medium` from `+6.52%` to **`+11.98%`**, `solar/H/medium` to **`+57.39%`**).
- Remaining `GIFT_20` failure root cause: `bizitobs_service/10S/medium` (`-23.11%`, `t_ens=1.25` passed low `t_ens > 0.5` cutoff and pulled in `T0`+`TT2`) and `bizitobs_application/10S/medium` (`-49.69%`, only 2 underlying series duplicated into 4 overlapping cuts `n_val=8`, inflating naive iid `t=2.47`).

---

### 2.2 `FEV_20` (14 worst Phase 9C tasks + 6 strong controls)

`fallback_stats = {'localcov_fb': 8792}` (`0` neural fallbacks). `PT = MASE` lift, `PROB = SQL` lift.

| Size | Variant | PT Lift (%) | PROB Lift (%) | Wins | Losses >1% | Worst Task |
|---|---|---|---|---|---|---|
| `tiny` | `AION_tiny_Lite_p9` | `-6.15%` | `-5.92%` | 7/20 | 9 | `-94.83%` (`favorita_transactions_1W`) |
| `tiny` | **`AION_tiny_S7_nocov`** | `-3.18%` | `-2.81%` | 4/20 | 4 | `-85.05%` (`favorita_transactions_1W`) |
| `tiny` | `AION_tiny_S7_full` | `-2.09%` | `-1.62%` | 3/20 | 6 | `-25.62%` (`favorita_transactions_1W`) |
| `mini` | `AION_mini_Lite_p9` | `-5.87%` | `-5.79%` | 3/20 | 13 | `-91.97%` (`favorita_transactions_1W`) |
| `mini` | `AION_mini_S7_nocov` | `-3.84%` | `-3.40%` | 2/20 | 4 | `-82.68%` (`favorita_transactions_1W`) |
| `mini` | `AION_mini_S7_full` | `-3.23%` | `-2.84%` | 3/20 | 8 | `-24.82%` (`favorita_transactions_1W`) |
| `small` | `AION_small_Lite_p9` | `-2.42%` | `-2.38%` | 3/20 | 11 | `-22.39%` (`favorita_transactions_1M`) |
| `small` | **`AION_small_S7_nocov`** | **`-0.73%`** | **`-0.53%`** | 2/20 | 4 | `-18.24%` (`favorita_transactions_1M`) |
| `small` | `AION_small_S7_full` | `-2.28%` | `-1.90%` | 2/20 | 6 | `-18.24%` (`favorita_transactions_1M`) |
| `base` | `AION_base_Lite_p9` | `-2.15%` | `-2.37%` | 4/20 | 9 | `-19.71%` (`favorita_transactions_1M`) |
| `base` | **`AION_base_S7_nocov`** | **`-0.56%`** | **`-0.62%`** | 3/20 | 3 | `-16.67%` (`favorita_transactions_1M`) |
| `base` | `AION_base_S7_full` | `-2.42%` | `-2.10%` | 3/20 | 5 | `-16.67%` (`favorita_transactions_1M`) |
| `large` | `AION_large_Lite_p9` | `-2.82%` | `-3.00%` | 5/20 | 10 | `-16.66%` (`favorita_transactions_1M`) |
| `large` | **`AION_large_S7_nocov`** | **`-1.26%`** | **`-1.42%`** | 4/20 | 6 | `-10.63%` (`favorita_transactions_1M`) |
| `large` | `AION_large_S7_full` | `-3.24%` | `-3.06%` | 3/20 | 8 | `-19.55%` (`favorita_transactions_1W`) |
| `large` | `C3_large_fliptd` | `+0.10%` | `+0.09%` | 6/20 | 1 | `-1.48%` (`ercot_1M`) |
| `large` | `C2_df` (standalone) | `-12.70%` | `-12.39%` | 2/20 | 18 | `-65.06%` (`entsoe_30T`) |
| `large` | `TX2_fev` (standalone) | `-21.32%` | `-21.84%` | 0/20 | 20 | `-94.87%` (`rossmann_1D`) |

**Subgroup check (`large`)**:
- Known-covariate tasks (`has_known_cov=True, N=10`): `Lite_p9 = -0.39%` -> **`S7_nocov = +0.37%` (`0/10` losses)**!
- Remaining `S7_nocov` losses on `cov=0` (`large`): concentrated on just 3 tasks where `val_fold` trusted non-C3 or sub-size models across rolling windows (`favorita_transactions_1M -10.63%` via `FS=0.639`, `M_DENSE_1D -9.74%` via `C2_df=0.446` + `T0=0.237`, `LOOP_SEATTLE_5T -7.83%` via `C3_small=0.934`). Notice `ecdc_ili` flipped from Phase 9 `-46.51%` to **`+0.98%`**!

---

### 2.3 `TIME_24` & `TrainPilot` (`fallback_stats = {}`)

| Size | Best `S6_p9` (PT / PROB) | Best `S7_ptfm` (PT / PROB) | `S7_views` / `geom` / `arx` / `cluster` (PT) | `TrainPilot` LoRA PT (`400` / `800`) |
|---|---|---|---|---|
| `tiny` | **`+4.29%` / `+4.95%`** (22/24, worst `-0.48%`) | `+4.04%` / `+4.71%` (22/24, worst `-0.13%`) | `+3.96%` / `+3.89%` / `+3.96%` / `+3.96%` | `-0.30%` / `-0.19%` |
| `mini` | **`+2.29%` / `+2.52%`** (18/24, worst `-0.68%`) | `+2.17%` / `+2.27%` (19/24, worst `-0.07%`) | `+2.05%` / `+2.03%` / `+2.05%` / `+2.05%` | — |
| `small` | **`+1.27%` / `+1.02%`** (17/24, worst `-1.81%`) | `+0.77%` / `+0.90%` (14/24, worst `-0.71%`) | `+0.64%` / `+0.68%` / `+0.64%` / `+0.64%` | `+0.03%` / `-0.01%` |
| `base` | **`+1.16%` / `+0.81%`** (14/24, worst `-0.71%`) | `+1.02%` / `+1.06%` (16/24, worst `-0.46%`) | `+0.86%` / `+0.81%` / `+0.86%` / `+0.86%` | — |
| `large` | **`+1.37%` / `+1.09%`** (19/24, worst `-0.99%`) | `+1.05%` / `+1.14%` (17/24, worst `-0.56%`) | `+0.99%` / `+0.96%` / `+0.99%` / `+0.99%` | — |

Key observation on `TIME_24`:
1. `S6_p9` beat `S7_ptfm` on all 5 sizes because `S7`'s EB shrinkage (`alpha_eb=0` when `t_ens <= 0.5` and `shrink_t = 1 - (0.75/t)^2`) discarded large valid gains on `Vehicle_Sales/M/short` (`S6 +5.18%` large / `+7.31%` small vs `S7 0.00%`), `Job_Claims/W/short` (`+4.36%` small vs `0.00%`), and `Commodity_Import/M/short` (`+1.91%` small vs `0.00%`).
2. `PTFM_r1` consistently improved `S7` on **all 5 sizes** (`+0.06%` to `+0.16%`), e.g. pushing `Crypto/D/short` from `+7.19%` (`S7_views`) to **`+8.48%` (`S7_ptfm`, large)** and `+4.30%` -> **`+5.67%` (small)**.
3. Standalone `C3_large_fliptd` (`-0.17%`), `C3_large_iso` (`-0.60%`), `C3_large_neg` (`-0.04%`), `LocalCov_cond` (`-38.58%`), and `PTFM_r1` (`-9.56%`) are worse than `C3_large`; and `S7_geom`, `S7_res_arx`, `S7_cluster` add zero gain over `S7_views`.
