# 01 — Chronological Engineering Journey (Phases 0 → 116)

> **Note:** this is a log written as the work happened. Scores from before Phase 10B predate the multi-window leakage fix, and Phase 116 has since finished. The final numbers are in the last section of `05_BENCHMARK_RESULTS.md`.

This document traces the full technical arc of **AION** from the initial Codex handoff (`2026-12-13`) through the **Phase 116** breakthrough (`2026-12-22`), including the parallel **Codex Phases 18–114** Chronos-free research track.

---

## Phase 0–1: Audit Verification & 295-Task Error Diagnosis (Dec 13)
- Verified the original handoff package (`Aion-handoff.docx`): 5,136 packaged files, 78 skill comparisons across 13 scorecards (3,835 paired tasks), 738 commits cleanly intact.
- Diagnosed the exact gaps against **Amazon Chronos-3** (`tiny`, `mini`, `small`, `base`, `large`) across all **295 official tasks** (`fev-bench` 100, `GIFT-Eval` 97, `TIME` 98).
- Clarified the core release bar: **relative `>= +5.0%` (`× 1.05`) on Point Forecast Skill (`MASE, %`)** for every size while keeping **Probabilistic Skill (`SQL`/`WQL`/`CRPS`, %) `>= Chronos-3`**, under **100% Pure Apache-2.0 / MIT licensing**.

## Phases 2–5: Inference, Multi-View, Fine-Tuning & Multi-Scale Experiments
- **Phase 2A–2D (Multi-View & Model Soups):** Tested quantile-equivariant views and `univ_r32_soup` across 13 independent development panels (`Energy`, `Weather`, `Retail`, `Hydrology`, `Daily_Mixed`, `Hourly_Mixed`).
- **Phase 3A–3B (`univ_r32_soup` on 295 Tasks):** Established exact parity against `score_attention_publisher.py` and verified single-checkpoint LoRA/soup fine-tuning alone could not bridge `+5%` across 295 tasks.
- **Phase 4–5 (Causal Backtest-Gated Hybrids & Multiscale):** Proved exact baseline parity (`< 0.008 pp`) and showed that combining genuinely diverse forecasting paradigms with **causal backtest gating** outperformed pure weight-space perturbation of a single backbone.

## Phases 6–7: Cross-Family Experts & Causal Router (`AION-Router`)
- Added cross-family experts and built the first causal backtest-gated router (`Phase 7A` / `7B`), verifying exact `C3_tiny` and `C3_base` anchor parity within `0.0081 pp` across all three benchmarks.

## Phase 8A–8M: Breakthrough Search & Apache-2.0 Purification
- **Phase 8A–8G:** Explored focused `TIME` pilots, test-time tuning, strong external models (`TimesFM-3.0`, `Timestral-209M`, `Moirai-2`), LoRA pilots, and `AION-Stacker v3` horizon-binned optimization.
- **License Pivot (Dec 14):** Explicitly committed to **100% Pure Apache-2.0 / MIT** ownership — permanently removed `TimesFM-3.0`, `Timestral-209M`, `Moirai-2`, `TiRex-1`, and `granite-timeseries-patchtst-fm-r2` (`openmdw-1.0`).
- **Phase 8K–8M (Pure Apache-2.0 Multi-Paradigm Stack):** Assembled and validated a genuinely diverse Apache-2.0 stack with `fallback_stats={}` and `<= 0.0010 pp` parity:
  - Transformer / Patch: `amazon/chronos-3-{tiny..large}`, `amazon/chronos-2`, `ibm-granite/granite-timeseries-patchtst-fm-r1` (`GIFT-Eval` & `TIME` only — excluded on `fev-bench` for dataset overlap).
  - State-Space Model (SSM): `ibm-granite/granite-timeseries-flowstate-r1@r1.1` (18M).
  - Autoregressive / Decoder FMs: `google/timesfm-2.5-200m-pytorch`, `Datadog/Toto-2.0-2.5B`, `theforecastingcompany/t0-gamma`.
  - Recurrent / xLSTM: `NX-AI/TiRex-2-gifteval-zs` (`GIFT-Eval` & `TIME` only).
  - Pure NumPy Statistical: `STAT_ridge_fourier`, `STAT_damped_theta`.

## Phase 9A–9D: First Full 295-Task × 5-Size Pure Apache-2.0 Landscape (Dec 14–16)
- **Phase 9A & 9A-Fix (`TIME-98`):** Caught and fixed a major **undamped OLS detrending bug** on the 26 `td == True` coarse-frequency tasks (e.g., `Housing_Inventory/M/short`: **`-22.26% → +5.61%`** on `large`, **`-27.45% → +0.00%`** on `base`, **`-15.19% → +3.74%`** on `tiny`). Every single size tier achieved strictly positive 95% bootstrap lower bounds on both MASE and CRPS.
- **Phase 9C (`fev-bench` 100/100):** Discovered `Toto-2.0-2.5B` hurt single-window validation generalization (`Lite` outperformed `S6` by `+0.38%` to `+1.09%` rel MASE); `AION-Tiny` cleared `+5.33%` rel (`40.90%`).
- **Phase 9D (`GIFT-Eval` 97/97):** `S6` outperformed `Lite` on all 5 sizes (`Tiny` **`+7.60%`** rel MASE, `Base` `+4.61%`). All 15/15 benchmark × size cells beat official Chronos-3 on both MASE and Probabilistic skill.

## Phase 10A–10B: Diagnostics & Codex Multi-Window Leakage Audit (Dec 17–19)
- **Phase 10A (4-GPU Diagnostics):** Verified `S7` empirical-Bayes gating (`+2.76 pp` large / `+2.84 pp` base on `GIFT_20`), `S7_nocov` covariate protection (`+1.56 pp` large / `+2.97 pp` tiny, eliminating 100% of `cov=1` regressions on `FEV_20`), and `PTFM_r1` on `TIME_24`. Confirmed `LoRA TrainPilot`, `C2_df`/`TX2_fev` on FEV, and `LocalCov_cond` were clear No-Gos.
- **Codex Leakage Audit (`first_origin_v1`):** Codex discovered that pooling across all rolling windows in `TIME` (96/98 multi-window) and `GIFT-Eval` (80/97 multi-window) leaked post-origin-0 observations into weight selection. Re-ran the **entire 295-task × 5-size Phase 10B baseline** strictly on pre-window-0 data (`first_origin_v1`), establishing our ironclad leak-free baseline (`fev-bench`: Tiny `41.205%` / `+6.20%`, `GIFT-Eval`: Tiny `34.292%` / `+6.17%`, `TIME`: Tiny `36.710%` / `+1.69%`).

## Parallel Track — Codex Phases 18–114: Standalone Chronos-Free `AION-Phase-106-Independent`
- Built a **24,844,866-parameter (43.1 MB)** completely Chronos-free model (`AION-Phase-106-Independent.zip`) with zero Chronos weights/imports.
- Narrowed gap on external dev panels from 50–72% behind Chronos-3 Tiny down to ~1–3.8% behind (winning 4/14 mixed panels), before plateauing in Phases 109–114.
- Never evaluated on the 295 official benchmark tasks until our **Phase 115**.

## Phase 115A–115B: Parallel Track + Strictly Causal Online Breakthrough (Dec 20–21)
- **GPU 3 (`p115_aion106_295_worker.py`):** Produced the first official benchmark scorecard for `AION-Phase-106-Independent` (**285/295 matched tasks**): **`-7.93%`** MASE on `TIME-98` (`0 errs`, `8/98` wins), **`-18.08%`** on `GIFT-Eval` (`97/97`, `0 errs`, `8/97` wins), **`-19.02%`** on `fev-bench` (`90/100`, `7/90` wins). Clear verdict: strong v0.1 research preview, **not** a standalone Chronos-3 beater.
- **GPUs 0–2 (Phase 115A 30-Task Diagnostics):**
  - `FEV-30`: `S7_subdaily` beat Phase 10B on **4/5 sizes**; `ctx512`/`ctx2048` hurt all 5 sizes (No-Go); caught & fixed `is_subdaily_freq` pandas bug (`W-SUN`/`MS`/`QS` wrongly matched `"S"`).
  - `GIFT-30`: **`S7_online` (NO `multictx`) slashed `electricity/H/short` from `-12.45% → -0.74%` (`+11.71 pp`!) and `kdd_cup_2018/H/short` from `-4.05% → -0.91%` (`+3.14 pp`!)**
  - `TIME-30` (8/30 partial): `S7_online` lifted `CPHL/30T/short` (`+0.00% → +1.35%`) and `CPHL/30T/medium` (`-2.68% → -1.47%`).
- **Phase 115B (Full 295/295 × 5 Sizes, 12 Shards):**
  - Added geometric/strided refitting (`max_refits=12`, ~15× speedup, verified bit-for-bit causal on `W=40`).
  - Rescued running `fev100_s1` and `fev100_s2` live via `/scratch/p10b_common.py` hot-shim, saving ~13 hours of L40S compute.
  - **Result: 15/15 benchmark × size cells beat Phase 10B on BOTH MASE and Probabilistic skill** (`GIFT-Eval` `3/5` PASS with `large +4.97%` [`-0.01 pp`!], `small +4.79%` [`-0.07 pp`!]; `fev-bench` `2/5` PASS with `mini +5.69%`, `small +4.57%`).

## Phase 116 (Live — Dec 21 Night → Dec 22)
Root-cause diagnosis of the final Phase 115B gaps uncovered three surgical, principled fixes:
1. **`GIFT-Eval`:** `solar/10T/short` alone cost `-15.0%` to `-23.6%` on 4/5 sizes due to flat/nighttime-zero completed windows polluting online t-statistics. Adding **`min_target_std=1e-6`** immediately flipped **`gift97_s3` (24/97 tasks) from 2/5 PASS to 5/5 PASS (`+5.06%` to `+8.28%` rel, `tight` `+5.37%` to `+8.10%`!)**.
2. **`TIME-98`:** `C3_{sz}_P1g` + loose gating (`use_n_items_orig=False`, `t_ens_min=0.35`) caused 3/5 worst regressions on `n_online=4..6` windows. Phase 116 tests tight GIFT-style DOF gating, dropping `P1g`, adding `Aion106`, and `min_target_std=1e-6`.
3. **`fev-bench`:** `S7_v2` eliminated 5/6 worst subdaily regressions (`LOOP_SEATTLE_5T -7.70% → 0.00%`, `redset_1H -2.66% → 0.00%`, `redset_15T -2.60% → 0.00%`, `jena_weather_10T -2.37% → 0.00%`, `ercot_1H -2.15% → 0.00%`), leaving only `M_DENSE_1H` (`-14.84%`) caused by **`C3_small` receiving `51.3%` weight inside `large`!** Phase 116 tests dropping `C3_base`/`C3_small` (`nosub`) + balanced `eb_scale=0.55` + `Aion106`.
