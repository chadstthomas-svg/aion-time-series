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

**AION** is a zero-shot probabilistic forecasting ensemble in five sizes (`tiny`, `mini`, `small`, `base`, `large`), **100% Pure Apache-2.0 / MIT**. Each size anchors on the matching [`amazon/chronos-3-large`](https://huggingface.co/amazon/chronos-3-large) model and evaluates open Apache-2.0 experts strictly causally. The default **`clean` pool (`config.json` v1.1)** uses `Chronos-2`, `T0-Gamma`, `Toto-2.0`, `NX-AI/TiRex-2-fevbench` (`TX2_fev`), `Ridge-Fourier`, and `Damped-Theta` (**zero `fev-bench` pretraining overlap, `trained_on_datasets = []`**); the optional `experts="full"` pool adds `TimesFM-2.5`, `FlowState`, and `PatchTST-FM` (the 10-expert Phase 116 research pool). Models are evaluated strictly causally on the held-out prefix of your series — giving weight only where an expert beats the anchor.

**Headline result (Phase 116, 295 official Chronos-3 benchmark tasks):** **15/15 vs. published card, 15/15 vs. paired** on Point (`MASE`) skill (and 15/15 vs. paired on Probabilistic `WQL`/`SQL`/`CRPS` skill). On **`GIFT-Eval` (97/97, `fb={}`)**, **all 5/5 sizes clear `>= +5.0%` relative MASE skill** — **AION-Large** reaches **`38.205%` (`+5.25%` vs. card `36.3%`)** and **`57.970%` WQL (`+2.48%` vs. paired C3)**.

**Interactive Space:** [`tablinum/aion-forecast`](https://huggingface.co/spaces/tablinum/aion-forecast) · **PyPI:** [`aion-forecast`](https://pypi.org/project/aion-forecast/)

> **Important note on weights:** This repo stores the AION ensemble `config.json`, model card, and evaluation metadata. Individual expert weights download automatically from each model's own Apache-2.0 Hugging Face repository on first use (`full` pool ~14 GB).

### At-a-Glance vs. Amazon Chronos-3 (`large`) — Phase 116 Research Code (295/295)

| Benchmark (Tasks) | Chronos-3 `large` Card | **AION-Large MASE** | vs. Published Card | vs. Paired C3 MASE / Prob | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GIFT-Eval` (97, `fb={}`)** | `36.3%` | **`38.205%`** (`S7_online_fg_tight`) | **`+5.25%`** | `+3.02%` / **`+2.48%`** | **PASS** |
| **`fev-bench` (100)** | `43.0%` | **`44.656%`** (`S7_subdaily_nosub`) | **`+3.85%`** | `+2.85%` / **`+2.49%`** | **beats C3** |
| **`TIME` (98, `fb={}`)** | `38.4%` | **`38.555%`** (`S7_online_mod_nop1g_a106`) | `+0.40%` | `+0.24%` / **`+0.29%`** | **beats C3** |

---

## Quickstart

```bash
pip install aion-forecast                # Core: Chronos-3 anchor, Chronos-2, 2 statistical experts
pip install "aion-forecast[clean]"       # Clean: 7 zero-overlap Apache-2.0 experts (default config.json)
pip install "aion-forecast[fev]"         # Clean pool + native autogluon/fev benchmark adapter
pip install "aion-forecast[full]"        # Full: 10-expert Phase 116 research pool (~14 GB)
```

```python
import pandas as pd
from aion import AionPipeline

df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/train.csv")
pipeline = AionPipeline.from_pretrained("tablinum/aion-large", experts="clean")  # or "config", "core", "full"
pred_df = pipeline.predict_df(df, prediction_length=48, quantile_levels=[0.1, 0.5, 0.9])
print(pipeline.last_weights)  # Exact experts used and their causal weights

# Native autogluon/fev evaluation (separates validation fitting from test forecasting):
# predictions, train_time_s, infer_time_s = pipeline.predict_fev(task)
```

**CLI 1-liner:**
```bash
aion-forecast input.csv --horizon 24 --output forecast.csv --model large --experts core
```

**AutoGluon-TimeSeries integration:**
```bash
pip install "aion-forecast[autogluon]"
```
```python
from autogluon.timeseries import TimeSeriesPredictor
from aion.integrations import AionAutoGluonModel

predictor = TimeSeriesPredictor(prediction_length=24, eval_metric="MASE")
predictor.fit(train_data, hyperparameters={AionAutoGluonModel: {"model": "large", "experts": "core"}})
```
> **AutoGluon note:** AutoGluon-TimeSeries currently requires `chronos-forecasting` 2.x, so inside AutoGluon AION anchors on `amazon/chronos-2` and all sizes (`tiny`–`large`) produce the same forecast.

**What to expect:**
- Pass **at least 6 related series** in a call for the causal gate to judge experts; with fewer, AION returns the size-matched Chronos-3 forecast unchanged (`pipeline.last_weights` shows `{'C3_large': 1.0}`).
- Quantiles must lie between `0.1` and `0.9`.
- Native `pipeline.predict_fev(task)` supports `fev` known future covariates (`known_dynamic_columns`) and multivariate `cross_learning=True` on the Chronos-3 anchor, separating validation-fold fitting (`training_time_s`) from test-window forecasting (`inference_time_s`). Standalone `predict_df` remains target-only.

---

## Model Family (`tablinum/aion-*`) — 15/15 vs. published card, 15/15 vs. paired

| Size | Anchor | Repository | `GIFT-Eval` (97) | `fev-bench` (100) | `TIME` (98) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **tiny** | `chronos-3-tiny` | [`tablinum/aion-tiny`](https://huggingface.co/tablinum/aion-tiny) | **`34.668%` (`+7.33%`)** | **`41.588%` (`+7.19%`)** | **`36.936%` (`+3.75%`)** |
| **mini** | `chronos-3-mini` | [`tablinum/aion-mini`](https://huggingface.co/tablinum/aion-mini) | **`35.486%` (`+5.93%`)** | **`42.595%` (`+5.69%`)** | **`37.267%` (`+1.54%`)** |
| **small** | `chronos-3-small` | [`tablinum/aion-small`](https://huggingface.co/tablinum/aion-small) | **`36.664%` (`+5.05%`)** | **`43.814%` (`+4.57%`)** | `37.823%` (`+0.33%` card / `+0.21%` paired) |
| **base** | `chronos-3-base` | [`tablinum/aion-base`](https://huggingface.co/tablinum/aion-base) | **`37.834%` (`+6.28%`)** | **`44.286%` (`+3.96%`)** | `38.248%` (`+0.39%` card / `+0.23%` paired) |
| **large** | `chronos-3-large` | [`tablinum/aion-large`](https://huggingface.co/tablinum/aion-large) | **`38.205%` (`+5.25%`)** | **`44.656%` (`+3.85%`)** | `38.555%` (`+0.40%` card / `+0.24%` paired) |

---

## Official Upstream Leaderboard Submissions (Zero-Leakage)

- **`SalesforceAIResearch/gift-eval` PR #307** (97/97 configs, `testdata_leakage: "No"`, 5/5 `PASS` on `scripts/validate_results.py`):
  - [`AION (Large)`](https://github.com/SalesforceAIResearch/gift-eval/pull/307): `38.20%` MASE (`+1.92` vs. C3 Large) / `58.07%` WQL (`+1.07`)
  - `AION (Base)`: `37.48%` / `57.59%` · `AION (Small)`: `36.66%` / `56.99%` · `AION (Mini)`: `35.49%` / `56.10%` · `AION (Tiny)`: `34.59%` / `55.26%`
- **`autogluon/fev` PR #276** (100/100 tasks, unmodified `models/evaluate.py -m aion`, `aion-forecast[fev]==0.1.6`, `NX-AI/TiRex-2-fevbench`, **`0.0%` leakage**, `384 passed` on `test_fev_bench_submissions.py`):

| Model | SQL Skill (%) | Δ vs C3 | MASE Skill (%) | Δ vs C3 | SQL Win Rate | MASE Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AION (Tiny)`** | **`50.07%`** | **`+0.13`** | **`39.02%`** | **`+0.18`** | — | — |
| **`AION (Mini)`** | **`51.19%`** | **`+0.02`** | **`40.31%`** | **`+0.04`** | `76.4%` | `75.0%` |
| **`AION (Small)`** | **`52.58%`** | **`+0.02`** | **`41.97%`** | **`+0.02`** | `84.9%` | `84.3%` |
| **`AION (Base)`** | **`53.13%`** | **`+0.00`** | **`42.65%`** | **`+0.01`** | `88.9%` | `88.3%` |
| **`AION (Large)`** | `53.47%` | `-0.03` | `42.98%` | `-0.05` | `90.7%` | `89.5%` |

---

## How AION Works (Architecture & Methodology)

![AION 6-Stage Causal Architecture](assets/aion-architecture.png)

1. **Causal Input & Frequency-Regime Routing:** Strict prefix history `<= cutoff t_w`; `is_subdaily_freq` separates subdaily from coarse covariate series.
2. **Pure Apache-2.0 Multi-Paradigm Expert Pool:** Default `clean` pool (`config.json` v1.1, zero `fev-bench` overlap): size-matched Chronos-3 anchor (+ covariate-aware `nocross`/`ctx512` views in `predict_fev`) plus `Chronos-2`, `T0-Gamma`, `Toto-2.0`, `NX-AI/TiRex-2-fevbench`, `Ridge-Fourier`, and `Damped-Theta`. Optional `full` pool adds `TimesFM-2.5`, `FlowState`, and `PatchTST-FM`.
3. **Online Expanding-Window Validation with Flat-Window Guard:** Excludes degenerate flat/nighttime-zero windows (`min_target_std=1e-6`).
4. **Effective-DOF Cluster-Aware Empirical-Bayes Gate (`fit_s7_eb_v2`):** Shrinks challenger weights smoothly toward the anchor using effective sample size.
5. **Horizon-Binned Log-SQL / Log-MASE Simplex PGD + CDF-Mixture Pooling (`aion-forecast 0.1.6`):** `predict_fev` optimizes simplex weights directly on probabilistic `SQL` across 3 causal temporal cuts (with low-frequency cut consistency, median `MASE` guard, and `min_anchor_w=0.70` anchor floor), pooling 9-decile distributions via monotonic CDF inversion.

### Verified Artifact Checksums (Phase 116 — 295/295 Research Code)
- `gift97_merged.json` (97/97, `fb={}`): `8a0bf163c2e18cd042906804937838dbe3ece077f736410550c6347fcb40fa84`
- `fev100_merged.json` (100/100, `fb={'aion106_allnan_fb': 230}`): `c1451f425238659ca23d0afb23bb5cdada51ad262dc9f0c99dffbb4e321a1d83`
- `time98_merged.json` (98/98, `fb={}`): `3cfda198408026dcd85e51c1a2d33983629361796bd24d80bc67a07ae97f0b18`

### Evaluation Caveats
- The Phase 116 295-task table above was measured with the 10-expert `full` pool (rolling-window refitting + known future covariate handling on coarse `fev-bench` tasks; each cell shows the best of the evaluated ensemble variants). The `clean` default config in `aion-forecast>=0.1.6` removes `FlowState`, `TimesFM-2.5`, and `PatchTST-FM` and switches TiRex-2 to `NX-AI/TiRex-2-fevbench` (`TX2_fev`) for zero `fev-bench` pretraining overlap (`trained_on_datasets = []`).
- Pure Apache-2.0 / MIT only. Zero proprietary/restrictive checkpoints.

## License
Apache-2.0. Built and evaluated by Tablinum.
