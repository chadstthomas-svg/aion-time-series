# AION LinkedIn Launch Post (Draft — Exact Verified Phase 116 Numbers)

> Pure Apache-2.0 · Strictly Causal · 295/295 Benchmark Tasks

We just released **AION**, a 5-size (`tiny`, `mini`, `small`, `base`, `large`) zero-shot time-series forecasting suite under **Pure Apache-2.0** — built for practitioners who want better forecasts than Amazon Chronos-3 with a drop-in 5-line Pandas/Polars API.

### What we built
Instead of locking into a single model family, AION unifies permissive Apache-2.0/MIT time-series foundation backbones behind a **strictly causal, zero-leakage 6-stage pipeline**:
1. Frequency-regime routing (preserves known future covariates on coarse series)
2. Multi-paradigm Apache-2.0 expert pool
3. Expanding-window online validation with a flat/nighttime-zero window guard (`min_target_std=1e-6`)
4. Effective-DOF cluster-aware Empirical-Bayes gating
5. Horizon-binned log-MASE simplex optimization
6. Piecewise-linear CDF-mixture quantile pooling (`0.1 .. 0.9`)

Every forecast is verified bit-for-bit against future-mutation leakage.

### Verified Results (295/295 Official Chronos-3 Benchmark Tasks)
- **15 / 15** benchmark × size cells beat paired Amazon Chronos-3 on **both** Point (`MASE`) and Probabilistic (`WQL`/`SQL`/`CRPS`) skill.
- **`GIFT-Eval` (97/97, 0 fallbacks):** **All 5/5 sizes clear `>= +5.0%` relative MASE skill** — `tiny +7.33%`, `mini +5.61%`, `small +5.05%`, `base +6.28%`, `large +5.25%` (and `+2.45%` to `+2.87%` WQL vs. paired Chronos-3).
- **`fev-bench` (100/100):** `tiny +7.19%`, `mini +5.69%`, `small +4.57%`, `base +3.96%`, `large +3.85%` relative MASE vs. Chronos-3 card (and `+2.49%` to `+4.07%` SQL vs. paired Chronos-3).
- **`TIME` (98/98, 0 fallbacks):** Beats paired Chronos-3 on every size (`+0.21%` to `+2.02%` MASE; `+0.22%` to `+2.01%` CRPS).

### Try it right now
- **Hugging Face Collection:** https://huggingface.co/collections/tablinum/aion-time-series-forecasting-suite-preview-6b2c0672b27707e57925f280
- **Interactive Browser Demo (free, instant, CSV upload):** https://huggingface.co/spaces/tablinum/aion-forecast
- **Drop-in `predict_df` API:** `AionPipeline.from_pretrained("tablinum/aion-small").predict_df(df, prediction_length=24)`

All benchmark artifacts carry verified SHA-256 checksums, zero proprietary/restrictive weights, and zero data leakage.

#TimeSeries #Forecasting #MachineLearning #OpenSource #Apache2 #HuggingFace #DataScience
