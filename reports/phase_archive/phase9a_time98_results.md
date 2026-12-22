# Phase 9A & 9A-Fix: Official Full 98-Task `TIME` Benchmark (All 5 Sizes, 100% Pure Apache-2.0)

## Executive Summary

We evaluated the **100% Pure Apache-2.0 AION stack** across **all 98 official `TIME` tasks** and **all 5 Chronos-3 size tiers (`tiny`, `mini`, `small`, `base`, `large`)** on 4 parallel L40S GPUs (`<gpu-node>`):

1. **Zero fallback degradation & exact protocol parity:** `fallback_stats == {}` across all shards (both raw Phase 9A and patched Phase 9A-Fix), `98/98` tasks merged (`72` untouched `td == False` high-frequency tasks + `26` patched `td == True` coarse-frequency tasks), and exact `Chronos-3` baseline parity is within `±0.0018 pp` on both MASE and CRPS across all 5 sizes.
2. **Undamped OLS detrending bug confirmed & fixed (Phase 9A-Fix):** Removing `C3_*_detrend`, `T0_detrend`, and `FS_detrend` on the 26 `td == True` tasks eliminated the catastrophic trend-reversal blowups on monthly series (e.g., `Housing_Inventory/M/short`: `-22.26% → +5.61%` on `large`, `-27.45% → +0.00%` on `base`, `-15.19% → +3.74%` on `tiny`) and improved **every size tier** on both MASE and Probabilistic CRPS, leaving **strictly positive 95% bootstrap lower bounds** on both metrics across all 5 sizes.
3. **`+5%` Goal Progress on `TIME` (98/98 tasks):**
   - **`AION_tiny_S6b`** achieves **`37.80%`** vs `Chronos-3-tiny` `35.64%` (**`+6.07% rel`**, `+2.16 pp`, `[+1.61, +2.81]`, `91/98` wins; `S6` wins `93/98`) and **Probabilistic CRPS `47.62%`** (`+1.75 pp`, `[+1.02, +2.49]`, `79/98` wins) — **clears the `+5%` target**.
   - **`Mini` / `Small` / `Base` / `Large`** win **76–90% of tasks** with statistically significant improvements across all 98 tasks (`+3.89% rel` / `+2.24% rel` / `+1.73% rel` / `+1.64% rel` and Prob `+0.41` to `+1.08 pp`), though `Mini`–`Large` remain below the `+5% rel` MASE threshold on `TIME` alone because `Chronos-3-{small,base,large}` is already much closer to the current Apache-2.0 auxiliary pool (`T0-gamma`, `Toto-2.0-2.5B`, `TimesFM-2.5`, `FlowState-r1.1`) on high-frequency `TIME` series.

> [!NOTE]
> All files in [run_phase9a_td_fix_l40s.py](file:///home/chad/.gemini/antigravity/brain/0c9a35ae-44df-4125-af87-42ba30b81299/scratch/run_phase9a_td_fix_l40s.py), [phase9a_time_td_fix_worker.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase9a_time98/phase9a_time_td_fix_worker.py), and [analyze_phase9a_tdfix_time98.py](file:///home/chad/.gemini/antigravity/brain/0c9a35ae-44df-4125-af87-42ba30b81299/scratch/analyze_phase9a_tdfix_time98.py) use 100% Apache-2.0 models and pure-NumPy causal statistical baselines (`zero TimesFM-3.0`, `zero Timestral-209M`).

---

## Clean Phase 9A-Fix vs Raw Phase 9A (`N = 98` Official `TIME` Tasks)

| Size | Variant | Parity MASE / Prob | Baseline MASE | AION MASE | Abs / **Rel** Gain (vs Raw Phase 9A) | 95% Boot CI (pp) | Task Wins (MASE) | AION Prob (CRPS) | Prob Gain (CI) | `+5%` Status (`TIME`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiny** | `AION_tiny_S6` | `-0.0003 / -0.0008 pp` | `35.64%` | `37.77%` | `+2.13 pp` / **`+5.97%`** (`+5.82%`) | `[+1.60, +2.74]` | `93/98` | `47.69%` | `+1.83 pp` (`[+1.12, +2.57]`) | **PASS (`>= +5%`)** |
| **Tiny** | **`AION_tiny_S6b`** | `-0.0003 / -0.0008 pp` | `35.64%` | **`37.80%`** | `+2.16 pp` / **`+6.07%`** (`+5.82%`) | `[+1.61, +2.81]` | `91/98` | `47.62%` | `+1.75 pp` (`[+1.02, +2.49]`) | **PASS (`>= +5%`)** |
| **Tiny** | `AION_tiny_Lite` | `-0.0003 / -0.0008 pp` | `35.64%` | `37.20%` | `+1.57 pp` / `+4.39%` (`+4.43%`) | `[+1.18, +1.94]` | `91/98` | `47.15%` | `+1.29 pp` (`[+0.78, +1.83]`) | Below `+5%` |
| **Mini** | **`AION_mini_S6b`** | `+0.0006 / -0.0018 pp` | `36.66%` | **`38.09%`** | `+1.42 pp` / **`+3.89%`** (`+3.55%`) | `[+1.01, +2.02]` | `87/98` | `47.87%` | `+1.01 pp` (`[+0.48, +1.62]`) | Below `+5%` (`-1.11%`) |
| **Mini** | `AION_mini_S6` | `+0.0006 / -0.0018 pp` | `36.66%` | `38.05%` | `+1.39 pp` / `+3.79%` (`+3.55%`) | `[+0.99, +1.96]` | `88/98` | `47.94%` | `+1.08 pp` (`[+0.55, +1.71]`) | Below `+5%` |
| **Mini** | `AION_mini_Lite` | `+0.0006 / -0.0018 pp` | `36.66%` | `37.68%` | `+1.01 pp` / `+2.76%` (`+2.62%`) | `[+0.69, +1.48]` | `81/98` | `47.58%` | `+0.72 pp` (`[+0.34, +1.18]`) | Below `+5%` |
| **Small** | **`AION_small_S6b`** | `+0.0002 / -0.0015 pp` | `37.70%` | **`38.54%`** | `+0.84 pp` / **`+2.24%`** (`+2.02%`) | `[+0.50, +1.39]` | `76/98` | `48.25%` | `+0.46 pp` (`[+0.19, +0.82]`) | Below `+5%` (`-2.76%`) |
| **Small** | `AION_small_S6` | `+0.0002 / -0.0015 pp` | `37.70%` | `38.50%` | `+0.81 pp` / `+2.14%` (`+2.02%`) | `[+0.48, +1.32]` | `78/98` | `48.32%` | `+0.54 pp` (`[+0.27, +0.90]`) | Below `+5%` |
| **Small** | `AION_small_Lite` | `+0.0002 / -0.0015 pp` | `37.70%` | `38.34%` | `+0.64 pp` / `+1.70%` (`+1.61%`) | `[+0.36, +1.09]` | `74/98` | `48.17%` | `+0.39 pp` (`[+0.16, +0.71]`) | Below `+5%` |
| **Base** | **`AION_base_S6`** | `+0.0007 / +0.0005 pp` | `38.11%` | **`38.77%`** | `+0.66 pp` / **`+1.73%`** (`+1.40%`) | `[+0.35, +1.13]` | `74/98` | `48.55%` | `+0.46 pp` (`[+0.20, +0.82]`) | Below `+5%` (`-3.27%`) |
| **Base** | `AION_base_S6b` | `+0.0007 / +0.0005 pp` | `38.11%` | `38.76%` | `+0.66 pp` / `+1.72%` (`+1.39%`) | `[+0.35, +1.13]` | `73/98` | `48.47%` | `+0.38 pp` (`[+0.10, +0.75]`) | Below `+5%` |
| **Base** | `AION_base_Lite` | `+0.0007 / +0.0005 pp` | `38.11%` | `38.63%` | `+0.52 pp` / `+1.37%` (`+1.01%`) | `[+0.25, +0.91]` | `74/98` | `48.41%` | `+0.33 pp` (`[+0.11, +0.64]`) | Below `+5%` |
| **Large** | **`AION_large_S6`** | `+0.0001 / -0.0002 pp` | `38.40%` | **`39.04%`** | `+0.63 pp` / **`+1.64%`** (`+1.37%`) | `[+0.36, +1.03]` | `79/98` | `48.69%` | `+0.41 pp` (`[+0.20, +0.69]`) | Below `+5%` (`-3.36%`) |
| **Large** | `AION_large_S6b` | `+0.0001 / -0.0002 pp` | `38.40%` | `39.03%` | `+0.63 pp` / `+1.63%` (`+1.36%`) | `[+0.36, +1.03]` | `77/98` | `48.59%` | `+0.31 pp` (`[+0.09, +0.61]`) | Below `+5%` |
| **Large** | `AION_large_Lite` | `+0.0001 / -0.0002 pp` | `38.40%` | `38.98%` | `+0.58 pp` / `+1.50%` (`+1.21%`) | `[+0.32, +0.95]` | `77/98` | `48.61%` | `+0.33 pp` (`[+0.14, +0.58]`) | Below `+5%` |

*(Note: Measured `Chronos-3` local scorecard baselines on `TIME` are `35.64% / 36.66% / 37.70% / 38.11% / 38.40%` for `tiny / mini / small / base / large` vs `36.1% / 37.0% / 37.9% / 38.4% / 38.5%` in the published table; local parity against the archived scorecard is `<= 0.0018 pp` on every size.)*

---

## Key `td == True` Task Recoveries (`S6` MASE Gain Before → After Patch)

| Task | `Tiny` | `Mini` | `Small` | `Base` | `Large` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Housing_Inventory/M/short` | `-15.19% → +3.74%` | `-14.51% → +9.10%` | `-13.12% → +4.00%` | `-27.45% → +0.00%` | `-22.26% → +5.61%` |
| `Uncertainty_1M/M/short` | `+11.02% → +11.21%` | `+5.38% → +5.43%` | `+5.55% → +5.55%` | `-8.12% → -2.93%` | `+2.28% → +2.19%` |
| `JOLTS/M/short` | `-3.53% → -4.51%` | `+3.63% → +3.51%` | `-0.10% → -0.29%` | `+2.83% → +2.10%` | `+2.48% → +2.20%` |
| `Commodity_Import/M/short` | `-0.69% → -0.68%` | `+0.02% → -0.11%` | `+1.44% → +0.85%` | `-2.67% → -2.76%` | `+2.74% → +2.65%` |
| `Auto_Production_SF/M/short` | `+21.03% → +21.06%` | `+2.43% → +1.98%` | `-1.08% → -1.08%` | `-0.79% → -0.47%` | `+0.08% → -0.10%` |

### Remaining Worst Tasks (`AION_*_S6`)
- **Tiny:** `JOLTS/M/short (-4.51%)`, `Commodity_Import/M/short (-0.68%)`, `US_Labor/M/short (-0.55%)`, `CPHL/15T/long (-0.14%)`, `current_velocity/15T/long (-0.11%)`
- **Mini:** `CPHL/15T/long (-2.98%)`, `NE_China_Wind/H/short (-1.22%)`, `current_velocity/5T/short (-0.22%)`
- **Small:** `CPHL/15T/long (-3.24%)`, `NE_China_Wind/H/long (-1.76%)`, `Auto_Production_SF/M/short (-1.08%)`
- **Base:** `Uncertainty_1M/M/short (-2.93%)`, `Commodity_Import/M/short (-2.76%)`, `CPHL/15T/long (-2.01%)`
- **Large:** `CPHL/15T/long (-2.94%)`, `Finland_Traffic/15T/long (-1.44%)`, `NE_China_Wind/H/medium (-0.90%)`

---

## Mean Stacker Weights Across Clean 98 Tasks

- **`Tiny`**: `T0_gamma_nosym` (`25.5%`), `TT_toto2_2p5B` (`25.2%`), `C3_tiny_P1g` (`11.6%`), `C3_tiny_ccross` (`8.7%`), `FM25_timesfm25` (`8.5%`), `C3_tiny` (`6.8%`), `FS_flowstate_18M` (`5.7%`), `T0_gamma_sym` (`3.8%`) | nonzero bias: `18/98`
- **`Mini`**: `TT_toto2_2p5B` (`21.8%`), `T0_gamma_nosym` (`21.1%`), `C3_mini_P1g` (`17.7%`), `C3_mini_ccross` (`13.0%`), `C3_mini` (`7.5%`), `FM25_timesfm25` (`6.8%`), `FS_flowstate_18M` (`4.8%`), `T0_gamma_sym` (`3.1%`) | nonzero bias: `19/98`
- **`Small`**: `C3_small_P1g` (`21.4%`), `C3_small` (`17.1%`), `C3_small_ccross` (`16.4%`), `TT_toto2_2p5B` (`15.8%`), `T0_gamma_nosym` (`12.9%`), `FM25_timesfm25` (`5.3%`), `FS_flowstate_18M` (`4.3%`), `STAT_damped_theta` (`2.9%`) | nonzero bias: `15/98`
- **`Base`**: `C3_base_ccross` (`23.5%`), `C3_base_P1g` (`19.6%`), `C3_base` (`19.1%`), `TT_toto2_2p5B` (`12.8%`), `T0_gamma_nosym` (`10.3%`), `FM25_timesfm25` (`4.9%`), `FS_flowstate_18M` (`3.8%`), `STAT_damped_theta` (`2.4%`) | nonzero bias: `14/98`
- **`Large`**: `C3_large` (`22.6%`), `C3_large_P1g` (`21.7%`), `C3_large_ccross` (`14.9%`), `TT_toto2_2p5B` (`9.9%`), `T0_gamma_nosym` (`8.3%`), `FM25_timesfm25` (`4.5%`), `FS_flowstate_18M` (`3.7%`), `C3_small` (`3.4%`) | nonzero bias: `16/98`

---

## Next Decision Point

Per plan: report these clean 98/98 `TIME` scores and hand back to planning before either:
1. Running **Phase 9B (`GIFT-Eval`, 97 tasks × 5 sizes)** and **Phase 9C (`fev-bench`, 100 tasks × 5 sizes)** with the clean stack to complete the full 295-task baseline across all 3 official suites, and/or
2. Exploring targeted **100% Pure Apache-2.0** upgrades (e.g., stronger cross-family / per-task context/normalization / causal residual/spectral learners or additional Apache-2.0 models) to push **`Mini`–`Large`** closer to `+5%` on `TIME`.

## Artifacts & Logs
- Summary JSON: [phase9a_time98_tdfix_summary.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9a_time98/phase9a_time98_tdfix_summary.json)
- Merged 98-task JSON: [phase9a_time98_tdfix_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase9a_time98/phase9a_time98_tdfix_merged.json)
- Patched worker: [phase9a_time_td_fix_worker.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase9a_time98/phase9a_time_td_fix_worker.py)
- Launcher log: [launcher_tdfix.log](file:///mnt/hdd/aion-2026-12-09-re-2/phase9a_time98/launcher_tdfix.log)
