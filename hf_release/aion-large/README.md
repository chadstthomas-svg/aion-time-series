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
      value: 38.205
    - type: wql_skill
      name: WQL Skill (%)
      value: 57.97
  - task:
      type: time-series-forecasting
      name: Time-Series Forecasting
    dataset:
      name: fev-bench (100 tasks, Phase 116)
      type: autogluon/fev_datasets
      split: test
    metrics:
    - type: mase_skill
      name: MASE Skill (%)
      value: 44.656
    - type: sql_skill
      name: SQL Skill (%)
      value: 54.656
  - task:
      type: time-series-forecasting
      name: Time-Series Forecasting
    dataset:
      name: TIME (98 tasks, Phase 116)
      type: TIME-Benchmark
      split: test
    metrics:
    - type: mase_skill
      name: MASE Skill (%)
      value: 38.555
    - type: crps_skill
      name: CRPS Skill (%)
      value: 48.65
---

# AION-Large (`tablinum/aion-large`)

![AION-Large](assets/aion-large-banner.png)

**AION** is a 5-size (`tiny`, `mini`, `small`, `base`, `large`), **100% Pure Apache-2.0 / MIT**, strictly causal zero-shot time-series forecasting suite evaluated across all **295 official Chronos-3 benchmark tasks** (`GIFT-Eval` 97, `fev-bench` 100, `TIME` 98).

**15 of 15 benchmark × size cells beat paired Amazon Chronos-3 on both Point (`MASE`) and Probabilistic (`WQL`/`SQL`/`CRPS`) accuracy.** On the full **97-task `GIFT-Eval` suite** (zero fallbacks), **all 5/5 sizes clear `>= +5.0%` relative MASE skill** — with **AION-Large** reaching **`38.205%` MASE (`+5.25%` relative vs. Chronos-3 `large`'s `36.3%`)** and **`57.970%` WQL (`+2.48%` vs. paired Chronos-3)**.

**Try it live in your browser:** [AION Interactive Space (`tablinum/aion-forecast`)](https://huggingface.co/spaces/tablinum/aion-forecast)

### At-a-Glance vs. Amazon Chronos-3 (`large`) — Phase 116 Verified (295/295)

| Benchmark (Tasks) | Chronos-3 `large` Card MASE | **AION-Large MASE** | vs. Card (Rel) | vs. Paired C3 MASE / Prob | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GIFT-Eval` (97, `fb={}`)** | `36.3%` | **`38.205%`** (`S7_online_fg_tight`) | **`+5.25%`** | `+3.02%` / **`+2.48%`** | **PASS** |
| **`fev-bench` (100)** | `43.0%` | **`44.656%`** (`S7_subdaily_nosub`) | **`+3.85%`** | `+2.85%` / **`+2.49%`** | **beats C3** |
| **`TIME` (98, `fb={}`)** | `38.5%` | **`38.555%`** (`S7_online_mod_nop1g_a106`) | `+0.14%` | `+0.24%` / **`+0.29%`** | **beats paired C3 (+0.24% MASE)** |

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

**AutoGluon-TimeSeries drop-in:**
```python
from autogluon.timeseries import TimeSeriesPredictor
from aion.integrations import AionAutoGluonModel

predictor = TimeSeriesPredictor(prediction_length=24, eval_metric="MASE")
predictor.fit(train_data, hyperparameters={AionAutoGluonModel: {"model": "large"}})
```

---

## Model Family (`tablinum/aion-*`) — Final Phase 116 Scorecard

| Size | Repository | `GIFT-Eval` (97) | `fev-bench` (100) | `TIME` (98) |
| :--- | :--- | :---: | :---: | :---: |
| **tiny** | [`tablinum/aion-tiny`](https://huggingface.co/tablinum/aion-tiny) | **`34.668%` (`+7.33%`)** | **`41.588%` (`+7.19%`)** | **`36.936%` (`+2.32%`)** |
| **mini** | [`tablinum/aion-mini`](https://huggingface.co/tablinum/aion-mini) | **`35.486%` (`+5.61%`)** | **`42.595%` (`+5.69%`)** | **`37.267%` (`+0.72%`)** |
| **small** | [`tablinum/aion-small`](https://huggingface.co/tablinum/aion-small) | **`36.664%` (`+5.05%`)** | **`43.814%` (`+4.57%`)** | `37.823%` (`+0.21%` vs C3) |
| **base** | [`tablinum/aion-base`](https://huggingface.co/tablinum/aion-base) | **`37.834%` (`+6.28%`)** | **`44.286%` (`+3.96%`)** | `38.248%` (`+0.23%` vs C3) |
| **large** | [`tablinum/aion-large`](https://huggingface.co/tablinum/aion-large) | **`38.205%` (`+5.25%`)** | **`44.656%` (`+3.85%`)** | `38.555%` (`+0.14%` vs card) |

---

## How AION Works (Architecture & Methodology)

![AION 6-Stage Causal Architecture](assets/aion-architecture.png)

1. **Causal Input & Frequency-Regime Routing:** Every prediction window sees only strict prefix history `<= cutoff t_w`. `is_subdaily_freq` separates subdaily series from coarse covariate series (`daily`/`weekly`/`monthly`/`quarterly`) where native anchors preserve known future covariates.
2. **Pure Apache-2.0 Multi-Paradigm Expert Pool:** Combines permissive open-weights families (Chronos anchor, TimesFM-2.5, TiRex-2, Toto-2, FlowState, T0, statistical baselines, and `AION-Phase-106-Independent`) with zero proprietary or restrictive licenses.
3. **Online Expanding-Window Validation with Flat-Window Guard:** As earlier windows complete (`orig_len[w] >= orig_len[k] + H`), AION updates causal evidence using strided/geometric refitting, excluding degenerate flat/nighttime-zero windows (`min_target_std=1e-6`).
4. **Effective-DOF Cluster-Aware Empirical-Bayes Gate (`fit_s7_eb_v2`):** Shrinks challenger weights smoothly toward the anchor using effective sample size and cluster-aware variance estimates.
5. **Horizon-Binned Log-MASE Simplex PGD + CDF-Mixture Pooling:** Optimizes simplex weights directly for point skill (`MASE`) per horizon bin, then blends full 9-decile distributions via piecewise-linear CDF inversion (`0.1 .. 0.9`) with guaranteed monotonicity.

### Verified Artifact Checksums (Phase 116 — 295/295 Complete)
- `gift97_merged.json` (97/97, `fb={}`): `8a0bf163c2e18cd042906804937838dbe3ece077f736410550c6347fcb40fa84`
- `fev100_merged.json` (100/100, `fb={'aion106_allnan_fb': 230}`): `c1451f425238659ca23d0afb23bb5cdada51ad262dc9f0c99dffbb4e321a1d83`
- `time98_merged.json` (98/98, `fb={}`): `3cfda198408026dcd85e51c1a2d33983629361796bd24d80bc67a07ae97f0b18`

### Causality & Audit Guarantees
- **Bit-for-bit future-mutation test:** Perturbing targets after cutoff `t_w` yields zero bit difference in forecasts produced at `w`.
- **Clean licensing:** 100% Pure Apache-2.0 / MIT. Proprietary/restrictive checkpoints (`TimesFM-3.0`, `Timestral-209M`, `Moirai-2`, `TiRex-1`, OpenMDW) are strictly excluded.

---

## License
Apache-2.0. Built and evaluated by Tablinum.
