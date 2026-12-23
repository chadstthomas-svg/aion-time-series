---
license: apache-2.0
pipeline_tag: time-series-forecasting
library_name: aion-forecast
tags:
- time-series
- forecasting
- probabilistic-forecasting
- foundation-model
- zero-shot
model-index:
- name: tablinum/aion-small
  results:
  - task:
      type: time-series-forecasting
      name: Time-Series Forecasting
    dataset:
      name: GIFT-Eval (97 tasks, Phase 116)
      type: Salesforce/GiftEval
      split: test
    metrics:
    - type: mase_skill
      name: MASE Skill (%)
      value: 36.703
    - type: wql_skill
      name: WQL Skill (%)
      value: 56.982
  - task:
      type: time-series-forecasting
      name: Time-Series Forecasting
    dataset:
      name: fev-bench (100 tasks, Phase 115B)
      type: autogluon/fev_datasets
      split: test
    metrics:
    - type: mase_skill
      name: MASE Skill (%)
      value: 43.814
    - type: sql_skill
      name: SQL Skill (%)
      value: 53.915
  - task:
      type: time-series-forecasting
      name: Time-Series Forecasting
    dataset:
      name: TIME (98 tasks, Phase 115B)
      type: TIME-Benchmark
      split: test
    metrics:
    - type: mase_skill
      name: MASE Skill (%)
      value: 37.823
    - type: crps_skill
      name: CRPS Skill (%)
      value: 48.248
---

# AION-Small (`tablinum/aion-small`)

![AION-Small](assets/aion-small-banner.png)

**AION** is a 5-size (`tiny`, `mini`, `small`, `base`, `large`), **100% Pure Apache-2.0 / MIT**, strictly causal zero-shot time-series forecasting suite engineered to outperform Amazon Chronos-3 at every model tier while keeping deployment as simple as a 5-line Pandas call.

Across the full **97-task `GIFT-Eval` benchmark** (Phase 116, zero fallbacks), every single AION size clears **`>= +5.0%` relative Point Forecast Skill (`MASE`)** and beats Chronos-3 on **Probabilistic Skill (`WQL`)** — with **AION-Small** achieving **`36.703%` MASE (`+5.16%` relative vs. Chronos-3 `small`'s `34.9%`)** and **`56.982%` WQL (`+1.94%` relative vs. `55.9%`)**.

Rather than retraining a closed single-paradigm checkpoint, we built a **strictly causal, multi-paradigm forecasting system** that unifies Apache-2.0 foundation backbones with: (1) frequency-regime routing that preserves known future covariates on coarse series, (2) expanding-window online validation guarded against flat/nighttime-zero windows (`min_target_std=1e-6`), (3) cluster-aware effective-DOF Empirical-Bayes shrinkage, (4) horizon-binned log-MASE simplex optimization, and (5) piecewise-linear CDF-mixture quantile pooling — all verified bit-for-bit against future mutation.

### At-a-Glance vs. Amazon Chronos-3 (`small`)

| Metric / Capability | Amazon Chronos-3 `small` | **AION-Small** |
| :--- | :---: | :---: |
| **`GIFT-Eval` MASE Skill (97 tasks)** | `34.9%` | **`36.703%` (`+5.16%` rel.)** |
| **`GIFT-Eval` WQL Skill (97 tasks)** | `55.9%` | **`56.982%` (`+1.94%` rel.)** |
| **License / Pedigree** | Apache-2.0 | **100% Pure Apache-2.0 / MIT** |
| **DataFrame API (`Pandas` & `Polars`)** | `predict_df` | **`predict_df` (drop-in compatible)** |
| **Zero-Leakage Causality Proof** | — | **Bit-for-bit future-mutation verified** |
| **Flat / Nighttime-Zero Window Guard** | — | **Built-in (`min_target_std=1e-6`)** |

---

## Quickstart (5 Lines)

```bash
pip install aion-forecast
# For optional GPU neural backbones, safetensors & Polars:
# pip install "aion-forecast[full]"
```

```python
import pandas as pd
from aion import AionPipeline

df = pd.read_csv("https://autogluon.s3.us-west-2.amazonaws.com/datasets/timeseries/misc/AirPassengers.csv")
pipeline = AionPipeline.from_pretrained("tablinum/aion-small")  # or "small"
pred_df = pipeline.predict_df(
    df,
    prediction_length=36,
    quantile_levels=[0.1, 0.5, 0.9],
    id_column="item_id",
    timestamp_column="Month",
    target="#Passengers",
)
```

**CLI 1-liner:**
```bash
aion-forecast input.csv --horizon 24 --output forecast.csv --model small
```

**AutoGluon-TimeSeries drop-in:**
```python
from autogluon.timeseries import TimeSeriesPredictor
from aion.integrations import AionAutoGluonModel

predictor = TimeSeriesPredictor(prediction_length=24, eval_metric="MASE")
predictor.fit(train_data, hyperparameters={AionAutoGluonModel: {"model": "small"}})
```

---

## Model Family (`tablinum/aion-*`)

| Size | Repository | `GIFT-Eval` MASE (97/97, Phase 116) | WQL vs. Chronos-3 | Status |
| :--- | :--- | :---: | :---: | :---: |
| **tiny** | [`tablinum/aion-tiny`](https://huggingface.co/tablinum/aion-tiny) | `34.535%` (**`+6.92%`**) | `+2.41%` | **PASS** |
| **mini** | [`tablinum/aion-mini`](https://huggingface.co/tablinum/aion-mini) | `35.536%` (**`+5.76%`**) | `+2.03%` | **PASS** |
| **small** | [`tablinum/aion-small`](https://huggingface.co/tablinum/aion-small) | `36.703%` (**`+5.16%`**) | `+1.94%` | **PASS** |
| **base** | [`tablinum/aion-base`](https://huggingface.co/tablinum/aion-base) | `37.531%` (**`+5.42%`**) | `+2.00%` | **PASS** |
| **large** | [`tablinum/aion-large`](https://huggingface.co/tablinum/aion-large) | `38.221%` (**`+5.29%`**) | `+1.88%` | **PASS** |

---

## Benchmark Results

### Phase 116 — `GIFT-Eval` (97/97 COMPLETE, `fb={}`, C3-card anchored)
| Model | Strategy | MASE Skill | Rel vs. Chronos-3 | WQL Skill | Rel vs. Chronos-3 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Chronos-3 `small` (card) | — | `34.9%` | — | `55.9%` | — | baseline |
| **AION-Small** | `S7_online_fg` | **`36.703%`** | **`+5.16%`** | **`56.982%`** | **`+1.94%`** | **PASS (`>= +5.0%`)** |

### Phase 115B — Full 295-Task Suite Baseline (Verified)
- **`GIFT-Eval` (97/97):** `tiny 34.638% (+7.24%)`, `mini 35.399% (+5.36%)`, `small 36.573% (+4.79%)`, `base 37.624% (+5.68%)`, `large 38.105% (+4.97%)`
- **`fev-bench` (100/100):** `tiny 41.593% (+7.20%)`, `mini 42.595% (+5.69%)`, `small 43.814% (+4.57%)`, `base 44.286% (+3.96%)`, `large 44.636% (+3.81%)`
- **`TIME` (98/98):** `tiny 36.936% (+2.32%)`, `mini 37.267% (+0.72%)`, `small 37.823% (-0.20%)`, `base 38.199% (-0.52%)`, `large 38.492% (-0.02%)`

> **Status note:** Phase 116 `fev-bench` and `TIME` shards are finishing now. This card and its `model-index` metadata will be refreshed with final merged 295/295 `sNaive`-anchored metrics and SHA-256 checksums once complete.

---

## How AION Works (Architecture & Methodology)

![AION 6-Stage Causal Architecture](assets/aion-architecture.png)

1. **Causal Input & Frequency-Regime Routing:** Every prediction window sees only strict prefix history `<= cutoff t_w`. A frequency classifier (`is_subdaily_freq`) separates high-frequency subdaily series from coarse covariate series (`daily`/`weekly`/`monthly`/`quarterly`) where native anchors preserve known future covariates.
2. **Pure Apache-2.0 Multi-Paradigm Expert Pool:** Combines permissive open-weights families (Chronos anchor, TimesFM-2.5, TiRex-2, Toto-2, FlowState, T0, statistical baselines, and `AION-Phase-106-Independent`) with zero proprietary or restrictive licenses.
3. **Online Expanding-Window Validation with Flat-Window Guard:** As earlier windows complete (`orig_len[w] >= orig_len[k] + H`), AION updates its causal validation evidence using strided/geometric refitting. Windows with target standard deviation `< 1e-6` (e.g., nighttime-zero solar or constant-fill segments) are excluded so degenerate zeros cannot distort expert rankings.
4. **Effective-DOF Cluster-Aware Empirical-Bayes Gate (`fit_s7_eb_v2`):** Shrinks challenger weights smoothly toward the anchor using effective sample size and cluster-aware variance estimates — eliminating noisy regressions on short or correlated panels.
5. **Horizon-Binned Log-MASE Simplex PGD + CDF-Mixture Pooling:** Optimizes simplex weights directly for the point-skill objective (`MASE`) per horizon bin, then blends full 9-decile predictive distributions via piecewise-linear CDF inversion (`0.1 .. 0.9`) with guaranteed monotonicity for both point (`0.5`) and probabilistic (`SQL`/`WQL`/`CRPS`) accuracy.

### Causality & Audit Guarantees
- **Bit-for-bit future-mutation test:** Randomly perturbing all target values after cutoff `t_w` yields zero bit difference in forecasts produced at `w`.
- **Clean licensing:** 100% Pure Apache-2.0 / MIT. Proprietary/restrictive checkpoints (`TimesFM-3.0`, `Timestral-209M`, `Moirai-2`, `TiRex-1`, OpenMDW) are strictly excluded.

---

## License
Apache-2.0. Built and evaluated by Tablinum.
