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
- name: tablinum/aion-large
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
      value: 38.221
    - type: wql_skill
      name: WQL Skill (%)
      value: 57.97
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
      value: 44.636
    - type: sql_skill
      name: SQL Skill (%)
      value: 54.645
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
      value: 38.492
    - type: crps_skill
      name: CRPS Skill (%)
      value: 48.595
---

# AION-Large (`aion-large`)

![AION-Large](assets/aion-large-banner.png)

**Pure Apache-2.0** zero-shot probabilistic and point time-series forecasting (`large` tier) with a **Chronos-2-compatible `predict_df` API**, strict zero-leakage causality, and flat/nighttime-zero window guarding (`min_target_std=1e-6`).

## 5-Line Quickstart

```bash
pip install aion-forecast
# For optional GPU neural backbones + Polars:
# pip install "aion-forecast[full]"
```

```python
import pandas as pd
from aion import AionPipeline

df = pd.read_csv("https://autogluon.s3.us-west-2.amazonaws.com/datasets/timeseries/misc/AirPassengers.csv")
pipeline = AionPipeline.from_pretrained("tablinum/aion-large")  # or "large"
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
aion-forecast input.csv --horizon 24 --output forecast.csv --model large
```

## Verified Benchmark Snapshot (`aion-large`)

### Phase 116 — `GIFT-Eval` (97/97 COMPLETE, `fb={}`, C3-card anchored)
| Model | Strategy | MASE Skill | Rel vs Chronos-3 | WQL Skill | Rel vs Chronos-3 | Status |
|---|---|---:|---:|---:|---:|---|
| Chronos-3 `large` (card) | — | `36.3%` | — | `56.9%` | — | baseline |
| **AION-large** | `S7_online_fg_tight` | **`38.221%`** | **`+5.29%`** | **`57.970%`** | **`+1.88%`** | **PASS (`>= +5.0%`)** |

### Phase 115B — Full 295-Task Baseline (Verified)
- **`GIFT-Eval` (97/97):** `tiny 34.638% (+7.24%)`, `mini 35.399% (+5.36%)`, `small 36.573% (+4.79%)`, `base 37.624% (+5.68%)`, `large 38.105% (+4.97%)`
- **`fev-bench` (100/100):** `tiny 41.593% (+7.20%)`, `mini 42.595% (+5.69%)`, `small 43.814% (+4.57%)`, `base 44.286% (+3.96%)`, `large 44.636% (+3.81%)`
- **`TIME` (98/98):** `tiny 36.936% (+2.32%)`, `mini 37.267% (+0.72%)`, `small 37.823% (-0.20%)`, `base 38.199% (-0.52%)`, `large 38.492% (-0.02%)`

> **Note:** Phase 116 `fev-bench` and `TIME` shards are currently in progress; this card will be updated with final merged 295/295 `sNaive`-anchored numbers and SHA-256 checksums once complete.


## Model Family (`tablinum/aion-*`)

| Size | Repository | GIFT-Eval (97/97, Phase 116) | WQL vs Chronos-3 | Status |
|---|---|---:|---:|---|
| **tiny** | [`tablinum/aion-tiny`](https://huggingface.co/tablinum/aion-tiny) | `34.535%` (**`+6.92%`**) | `+2.41%` | **PASS** |
| **mini** | [`tablinum/aion-mini`](https://huggingface.co/tablinum/aion-mini) | `35.536%` (**`+5.76%`**) | `+2.03%` | **PASS** |
| **small** | [`tablinum/aion-small`](https://huggingface.co/tablinum/aion-small) | `36.703%` (**`+5.16%`**) | `+1.94%` | **PASS** |
| **base** | [`tablinum/aion-base`](https://huggingface.co/tablinum/aion-base) | `37.531%` (**`+5.42%`**) | `+2.00%` | **PASS** |
| **large** | [`tablinum/aion-large`](https://huggingface.co/tablinum/aion-large) | `38.221%` (**`+5.29%`**) | `+1.88%` | **PASS** |

## AutoGluon-TimeSeries Integration
```python
from autogluon.timeseries import TimeSeriesPredictor
from aion.integrations import AionAutoGluonModel

predictor = TimeSeriesPredictor(prediction_length=24, eval_metric="MASE")
predictor.fit(train_data, hyperparameters={AionAutoGluonModel: {"model": "large"}})
```

## License
Apache-2.0. Strictly causal validation (`first_origin_v1` + online expanding windows with `min_target_std=1e-6`).
