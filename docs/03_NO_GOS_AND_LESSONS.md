# 03 — Complete Catalog of No-Gos & Lessons Learned

> **Note:** entries marked as being tested in Phase 116 were written before it finished. The final numbers are in the last section of `05_BENCHMARK_RESULTS.md`.

Recording what **did not** work with exact verified empirical evidence prevents wasting GPU cycles repeating dead ends.

| Experiment / Idea | Benchmark / Scope | Verified Result | Root Cause | Verdict |
|---|---|---|---|---|
| **Short LoRA fine-tuning (`TrainPilot`, 400–800 steps, 17k windows)** | `TIME_24` (Phase 10A) | `C3_tiny`: `-0.30%` to `-0.08%`; `C3_small`: `-0.01%` to `+0.03%` | Chronos-3 is already heavily pretrained; short LoRA drifts calibration without new signal | **NO-GO** |
| **`LocalCov_cond` (local conditional covariance view)** | `TIME_24`, `FEV_20`, `GIFT_20` (Phase 10A) | `-38.58%` TIME (`8,792` fallbacks FEV, `64` fallbacks GIFT) | Numerical instability / ill-conditioned empirical covariance on short/sparse series | **NO-GO** |
| **`C2_df` & `TX2_fev` on `fev-bench`** | `FEV_20` (Phase 10A) | `TX2_fev`: `-21.32%` (`0/20` wins); `C2_df`: `-12.70%` (`2/20` wins) | DataFrame/covariate adapter mismatch dragged `favorita_transactions_1W` (`-19.55%`) and `solar_1W` (`-18.76%`) | **NO-GO on FEV** |
| **`C3_neg` (sign-flip view)** | `TIME_24` (Phase 10A) | `-0.04%` PT | Chronos-3 is already nearly sign-equivariant; extra compute with zero lift | **NO-GO** |
| **`C3_iso` (channel-isolated view)** | `TIME_24` & `GIFT_20` (Phase 10A) | `-0.60%` TIME / `-4.92%` GIFT | Drops useful cross-variate attention signal | **NO-GO** |
| **Alternative combiners (`S7_geom`, `S7_res_arx`, `S7_cluster`)** | `TIME_24` (Phase 10A) | All `<= S7_views` | Added variance / bias compared to CDF-mix + EB-gated horizon-binned log-MASE PGD | **NO-GO** |
| **Multi-context views (`ctx512`, `ctx2048`) on `fev-bench` & `GIFT-Eval`** | `FEV-30` & `GIFT-30` (Phase 115A) | `FEV-30 large`: `-0.43% → -1.14%` (`boomlet_285 -14.35%`); `GIFT-30`: `electricity/H/short -0.74% → -12.94%`, `bitbrains +0.93% → -0.95%` | Extra correlated Chronos views overfit short validation folds and pick noisy truncated windows | **NO-GO on FEV/GIFT** |
| **Online residual bias correction (`apply_online_residual_correction`)** | `GIFT-97` & `TIME-98` (Phase 115B) | Hurt MASE (`-0.06` to `-0.19 pp`) and Prob (`-0.5%` to `-0.8%`) across all 5 sizes on both suites | Post-hoc additive shift hurts quantile calibration when level bias is non-stationary | **NO-GO** |
| **`C3_{sz}_P1g` (log+seasonal transform blend) on `TIME-98`** | `TIME-98` (Phase 115B) | Active on `30/98` tasks; caused 3 of worst 5 regressions (`Vehicle_Sales -3.60%`, `US_Term_Structure -3.02%`, `CPHL/30T/medium -1.89%`) | Transform blend overfits small `n_online` folds on monthly/medium tasks *(being ablated out in Phase 116)* | **Suspect / Testing removal** |
| **`Toto-2.0-2.5B` on `fev-bench` (`S6` vs `Lite`)** | `fev-bench` 100 (Phase 9C) | Removing `Toto-2` (`Lite`) lifted all 5 sizes (`+0.38%` to `+1.09%` rel) under loose Phase 9 gating | Over-weighted (`0.116–0.196`) on single-window validation *(safe once tightly DOF-gated in `S7_nocov`/`S7_v2`)* | **Safe only with tight EB gate** |
| **Undamped OLS detrending (`*_detrend`)** | `TIME-98` (Phase 9A) | Catastrophic blowups on monthly series (`Housing_Inventory -27.45%`) | Extrapolates noisy linear slopes across horizons | **FIXED (removed in Phase 9A-Fix)** |
| **Post-hoc tiny residual adapters on frozen `AION-Tiny`** | Codex Phases 109–114 | Plateaued (`-3.78%` on fresh Phase 111 panel; oracle ceiling `< 4%` on 12/14 panels) | Model capacity/pretraining bottleneck, not adapter architecture | **NO-GO (needs scale + covariates)** |
| **Standalone `AION-Phase-106-Independent` (24.8M, zero Chronos) as C3 beater** | 285/295 official tasks (Phase 115) | `TIME -7.93%`, `GIFT-Eval -18.08%`, `fev-bench -19.02%` vs C3-Tiny | Univariate only (no covariates/cross-learning), 2048 context cap, smaller pretraining | **Ensemble expert only (not standalone C3 beater)** |
| **Sub-size `C3_small` inside `AION_large` (`M_DENSE_1H`)** | `fev-bench` 100 (Phase 115B) | `C3_small` grabbed `51.3%` weight inside `large`, causing `-14.84%` blow-up | Correlated same-family smaller model overfit validation fold *(testing `nosub` removal in Phase 116)* | **Testing removal in Phase 116** |
