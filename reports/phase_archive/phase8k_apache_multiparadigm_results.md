# Phase 8K Results: 100% Pure Apache-2.0 Multi-Paradigm Stack + `AION-Stacker v3.3` (`Large TIME_24`)

**Status:** Completed (`Pod status: Succeeded 0`, `tirex2_active=True`, `t0_active=True`, `flowstate_active=True`, `fallback_stats={}`, parity `<= 0.0010 pp`).  
**License Posture:** **100% Pure Apache-2.0** (zero `TimesFM-3.0`, zero `Timestral-209M`, zero `Moirai-2`, zero `C3_base`/`C3_small`).  
**GPU Job:** `tsfm-aion-p8k-35944aa8` (`<gpu-node>`, `1x L40S 48 GB`).  
**Artifacts / Code:**
- Worker: [phase8k_apache_worker.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase8k/phase8k_apache_worker.py)
- Launcher: [run_phase8k_l40s.py](file:///home/chad/.gemini/antigravity/brain/0c9a35ae-44df-4125-af87-42ba30b81299/scratch/run_phase8k_l40s.py)
- Analysis: [analyze_phase8k.py](file:///home/chad/.gemini/antigravity/brain/0c9a35ae-44df-4125-af87-42ba30b81299/scratch/analyze_phase8k.py)
- Results & summary: `/mnt/hdd/aion-2026-12-09-re-2/phase8k/phase8k_results.json`, `/mnt/hdd/aion-2026-12-09-re-2/phase8k/phase8k_summary.json`

---

## 1. Parity & Runtime Verification

| Check | Result |
| :--- | :--- |
| `C3_large` vs Archived Scorecard (`TIME_24`) | **MASE `-0.0006 pp`**, **Prob `-0.0010 pp`** |
| `TX_tirex2` (`NX-AI/TiRex-2-gifteval-zs`, Apache-2.0) | Active & smoke-tested across all `24` tasks |
| `T0_gamma` (`theforecastingcompany/t0-gamma`, Apache-2.0) | Active & smoke-tested across all `24` tasks |
| `FS_flowstate_18M` (`ibm-granite/granite-timeseries-flowstate-r1@r1.1`) | Active & smoke-tested across all `24` tasks |
| Runtime fallback stats (`fallback_stats`) | `{}` (`0` NaNs / `0` fallbacks) |

---

## 2. Aggregate Scores (`TIME_24` & `TIME_8`, Ref: `C3_large`)

### A. `TIME_24` Stratified Benchmark (`N = 24`)

| Variant | Point Skill (`MASE, %`) | Diff (`pp`) | Rel Gain (`%`) | 95% CI (`pp`) | Wins | Prob Skill (`%`) | Prob Diff (`pp`) | Prob Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_large` (baseline) | `35.62%` | `—` | `—` | `—` | `—` | `49.71%` | `—` | `—` |
| `C3_large_P1g` | `35.69%` | `+0.06` | `+0.18%` | `[-0.18, +0.32]` | `13/24` | `49.57%` | `-0.13` | `11/24` |
| `C3_large_ccross` | `35.51%` | `-0.11` | `-0.31%` | `[-0.46, +0.16]` | `5/24` | `49.71%` | `+0.00` | `4/24` |
| `TX_tirex2` | `30.10%` | `-5.52` | `-15.50%` | `[-8.95, -2.90]` | `4/24` | `44.23%` | `-5.48` | `2/24` |
| `TX_detrend` | `28.75%` | `-6.87` | `-19.28%` | `[-10.38, -4.06]` | `5/24` | `43.24%` | `-6.46` | `3/24` |
| `T0_gamma` | `32.50%` | `-3.13` | `-8.77%` | `[-5.28, -1.31]` | `5/24` | `47.30%` | `-2.40` | `8/24` |
| `T0_detrend` | `31.84%` | `-3.79` | `-10.63%` | `[-5.80, -1.99]` | `4/24` | `46.78%` | `-2.93` | `5/24` |
| `FS_flowstate_18M` | `26.58%` | `-9.05` | `-25.40%` | `[-13.79, -5.36]` | `2/24` | `42.58%` | `-7.13` | `2/24` |
| `FS_detrend` | `27.48%` | `-8.14` | `-22.86%` | `[-11.70, -5.09]` | `3/24` | `43.08%` | `-6.63` | `1/24` |
| `FM25_timesfm25` | `29.09%` | `-6.53` | `-18.34%` | `[-10.10, -3.56]` | `3/24` | `43.54%` | `-6.17` | `3/24` |
| `TT_toto2_2p5B` | `32.41%` | `-3.21` | `-9.01%` | `[-5.56, -1.34]` | `6/24` | `47.45%` | `-2.26` | `6/24` |
| `L_R3_apache` | `36.26%` | `+0.64` | `+1.79%` | `[+0.23, +1.16]` | `17/24` | `50.12%` | `+0.41` | `14/24` |
| `L_S5_logmase` | `36.55%` | `+0.92` | `+2.60%` | `[+0.41, +1.58]` | `17/24` | `50.27%` | `+0.56` | `16/24` |
| **`L_S6_hbin_cdf`** | **`36.72%`** | **`+1.10`** | **`+3.08%`** | `[+0.53, +1.84]` | **`20/24`** | **`50.28%`** | **`+0.58`** | **`19/24`** |
| **`L_S6p_hbin_nonneg`** | **`36.72%`** | **`+1.10`** | **`+3.08%`** | `[+0.53, +1.84]` | **`20/24`** | **`50.28%`** | **`+0.58`** | **`19/24`** |
| `L_S9_eb_series` | `36.38%` | `+0.76` | `+2.14%` | `[+0.21, +1.51]` | `18/24` | `50.08%` | `+0.38` | `17/24` |
| `Oracle_apache` (`11` experts) | `36.67%` | `+1.05` | `+2.94%` | — | `16/24` | `—` | `—` | `—` |

### B. `TIME_8` Benchmark (`N = 8`) — Clears `+5.0% rel` on Pure Apache-2.0!

| Variant | Point Skill (`MASE, %`) | Diff (`pp`) | Rel Gain (`%`) | 95% CI (`pp`) | Wins | Prob Skill (`%`) | Prob Diff (`pp`) | Prob Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_large` (baseline) | `30.80%` | `—` | `—` | `—` | `—` | `54.49%` | `—` | `—` |
| **`L_S6_hbin_cdf`** | **`32.38%`** | **`+1.59`** | **`+5.15%`** | `[+0.24, +3.71]` | **`7/8`** | **`54.90%`** | **`+0.41`** | **`6/8`** |
| **`L_S6p_hbin_nonneg`** | **`32.38%`** | **`+1.59`** | **`+5.15%`** | `[+0.24, +3.71]` | **`7/8`** | **`54.90%`** | **`+0.41`** | **`6/8`** |
| `L_S9_eb_series` | `31.86%` | `+1.06` | `+3.45%` | `[-0.19, +3.24]` | `5/8` | `54.53%` | `+0.04` | `5/8` |
| `Oracle_apache` (`11` experts) | `31.97%` | `+1.18` | `+3.82%` | — | `5/8` | `—` | `—` | `—` |

---

## 3. Key Findings & Diagnosis

1. **Pure Apache-2.0 Clears `+5%` on `TIME_8` and Beats Its Own Oracle:**
   - With zero `TimesFM-3.0` and zero `Timestral-209M`, `L_S6_hbin_cdf` achieves **`+5.15% rel`** on `TIME_8` (`7/8` wins, Prob `+0.41 pp` `6/8` wins) — **beating single-expert `Oracle_apache` (`+3.82% rel`) by `+1.33% rel`** — and achieves **`+3.08% rel`** on `TIME_24` (`20/24` wins, Prob `+0.58 pp` `19/24` wins), again beating `Oracle_apache` (`+2.94% rel`)!
2. **`t0-gamma` (`Apache-2.0`) is a Genuine Complementary Breakthrough:**
   - `T0_gamma` / `T0_detrend` won `4/24` single-expert Oracles outright and lifted key tasks:
     - `Job_Claims/W/short`: `T0_gamma` `+8.11%` -> pushed `L_S6` to **`+8.63%`** and `L_S9` to **`+9.02%`** (vs Phase 8J's `+0.38%`)!
     - `Oil_Price/B/short`: `T0_gamma` `+2.17%` -> pushed `L_S6` to **`+1.96%`** (vs Phase 8H's `+1.05%`)!
     - `Commodity_Import/M/short`: `T0_detrend` **`+3.25%`**, `Online_Retail_2_UCI/D/short`: `T0_gamma` **`+2.87%`**, `CPHL/H/long`: `T0_gamma` **`+6.64%`**.
   - By contrast, `NX-AI/TiRex-2-gifteval-zs` (`-15.50%` standalone, `0/24` Oracle wins) did not add Oracle wins (best tasks: `CPHL +4.81%`, `Job_Claims +2.41%` / `TX_detrend +3.75%`, `WUI_Global +0.63%`).
3. **Why `L_S6p` Matched `L_S6` and Why `L_S9_eb_series` Overfit:**
   - `L_S6p_hbin_nonneg` equaled `L_S6_hbin_cdf` (`36.72%`) because per-expert `apply_domain_postproc` + convex Mixture-CDF pooling already preserved non-negativity.
   - `L_S9_eb_series` (`+2.14% rel` vs `+3.08%` for `L_S6`) overfit noisy per-series validation losses on short validation subsets (`Australia_Solar -1.12%`, `Water_Quality_Darwin -1.02%`, `Finland_Traffic -0.36%`, `Auto_Production_SF -0.54%`) when deviating away from the task-level stacker.
4. **Remaining Gap (`+3.08%` vs `+5.0%` on `Large TIME_24`):**
   - Look at `Oracle_apache` (`+2.94%`) vs Phase 8H's `Oracle_commercial` (`+4.30%`, with `Timestral-209M`) and Phase 8I's `Oracle_commercial` (`+4.91%`, with `C3_base` + `Timestral-209M`): on `TIME_24` `L_S6_hbin_cdf` is already capturing **105% of the current Apache-2.0 Oracle (`+3.08%` vs `+2.94%`)**, meaning further gains on `Large TIME_24` require expanding Oracle headroom cleanly (either via additional strong Apache-2.0 experts like `TiRex-1` / `TiRex-2` full or `t0-beta`/`t0-alpha` or Chronos-3 feature-level improvements such as causal covariate/cross-learning/ensembling across sub-scales without overfitting validation).

Handing back to planning via `enter_plan_mode`.
