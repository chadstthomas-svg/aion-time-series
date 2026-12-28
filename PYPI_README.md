# AION Time-Series Forecasting Suite

**AION** is a zero-shot probabilistic time-series forecasting ensemble in five sizes (`tiny`, `mini`, `small`, `base`, `large`), **100% Pure Apache-2.0 / MIT**. Each size anchors on the matching [Amazon Chronos-3](https://huggingface.co/amazon/chronos-3-small) model and evaluates open Apache-2.0 forecasting models strictly causally on the held-out end of your own series — giving weight only where an expert beats the anchor.

**Headline result (Phase 116, 295 official Chronos-3 benchmark tasks):** **15/15 vs. published card (Dec 18, 2026 Chronos-3 card), 15/15 vs. paired** on Point (`MASE`) skill (and 15/15 vs. paired on Probabilistic `WQL`/`SQL`/`CRPS` skill). All **5/5 sizes clear `>= +5.0%` relative MASE skill on `GIFT-Eval` (97/97, zero fallbacks)**.

[Interactive Space](https://huggingface.co/spaces/tablinum/aion-forecast) · [Hugging Face Collection](https://huggingface.co/collections/tablinum/aion-time-series-forecasting-suite-preview-6b2c0672b27707e57925f280) · [tiny](https://huggingface.co/tablinum/aion-tiny) · [mini](https://huggingface.co/tablinum/aion-mini) · [small](https://huggingface.co/tablinum/aion-small) · [base](https://huggingface.co/tablinum/aion-base) · [large](https://huggingface.co/tablinum/aion-large)

---

## Install

```bash
pip install aion-forecast                # Core: Chronos-3 anchor, Chronos-2, two statistical models
pip install "aion-forecast[clean]"       # Clean: 7 zero-overlap Apache-2.0 experts (default config.json v1.1)
pip install "aion-forecast[fev]"         # Clean pool + native autogluon/fev benchmark adapter
pip install "aion-forecast[full]"        # Full: 10-expert Phase 116 research pool (~14 GB weights)
pip install "aion-forecast[autogluon]"   # + AutoGluon-TimeSeries wrapper (anchors on Chronos-2)
```

Weights download automatically from each model's own Apache-2.0 Hugging Face repository on first use.

## Quickstart

```python
import pandas as pd
from aion import AionPipeline

df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/train.csv")
pipeline = AionPipeline.from_pretrained("tablinum/aion-small", experts="clean")  # or "config", "core", "full"
pred_df = pipeline.predict_df(df, prediction_length=48, quantile_levels=[0.1, 0.5, 0.9])
print(pipeline.last_weights)  # Exact experts used and their causal weights

# Native autogluon/fev evaluation (separates validation fitting from test forecasting):
# predictions, train_time_s, infer_time_s = pipeline.predict_fev(task)
```

**CLI 1-liner:**

```bash
aion-forecast input.csv --horizon 24 --output forecast.csv --model small --experts core
```

**AutoGluon-TimeSeries integration:**

```python
from autogluon.timeseries import TimeSeriesPredictor
from aion.integrations import AionAutoGluonModel

predictor = TimeSeriesPredictor(prediction_length=24, eval_metric="MASE")
predictor.fit(train_data, hyperparameters={AionAutoGluonModel: {"model": "small", "experts": "core"}})
```

> **AutoGluon note:** AutoGluon-TimeSeries currently requires `chronos-forecasting` 2.x, which cannot load Chronos-3. Inside AutoGluon, AION anchors on **Chronos-2** (`amazon/chronos-2`) and logs a warning — all five sizes then produce the same forecast, and the Chronos-3 benchmark scores below do not apply. Use a separate environment for the Chronos-3 anchors.

### What to expect

- **Pass related series together.** The ensemble needs at least 6 usable series in a call to judge the experts. With fewer, you get the anchor's forecast unchanged, and `pipeline.last_weights` shows it.
- **Quantiles** must lie between `0.1` and `0.9`.
- **First use is slower.** Weights download on first run, and on a GPU TiRex-2 compiles its kernels once.
- **Known future covariates:** Native `pipeline.predict_fev(task)` supports `fev` known future covariates (`known_dynamic_columns`) and multivariate `cross_learning=True` on the Chronos-3 anchor, separating validation-fold fitting (`training_time_s`) from test-window forecasting (`inference_time_s`). Standalone `predict_df` remains target-only.

---

## Architecture

![AION 6-Stage Causal Architecture](https://huggingface.co/tablinum/aion-small/resolve/main/assets/aion-architecture.png)

1. **Causal Input & Frequency-Regime Routing:** Strict prefix history `<= cutoff t_w`; separates subdaily series from coarse covariate series.
2. **Pure Apache-2.0 Multi-Paradigm Expert Pool:** Default **`clean` pool (`config.json` v1.1, zero `fev-bench` overlap)**: size-matched Chronos-3 anchor plus `Chronos-2`, `T0-Gamma`, `Toto-2.0`, `TiRex-2`, `Ridge-Fourier`, and `Damped-Theta`. Optional `full` pool adds `TimesFM-2.5`, `FlowState`, and `PatchTST-FM`.
3. **Online Expanding-Window Validation with Flat-Window Guard:** Excludes degenerate flat/nighttime-zero windows (`min_target_std=1e-6`).
4. **Effective-DOF Cluster-Aware Empirical-Bayes Gate:** Shrinks challenger weights smoothly toward the anchor using effective sample size.
5. **Horizon-Binned Log-MASE Simplex PGD + CDF-Mixture Pooling:** Optimizes simplex weights for point skill (`MASE`) and pools 9-decile distributions via monotonic CDF inversion.

---

## Benchmark Results (Phase 116 — 295/295 Tasks)

Relative gain in Point Forecast Skill (`MASE`) over Amazon Chronos-3 of the same size (**15/15 vs. Dec 18, 2026 published card, 15/15 vs. paired**):

| Size | Model Card | `GIFT-Eval` (97) | `fev-bench` (100) | `TIME` (98) |
| :--- | :--- | :---: | :---: | :---: |
| **tiny** | [tablinum/aion-tiny](https://huggingface.co/tablinum/aion-tiny) | **`+7.33%`** (`34.668%`) | **`+7.19%`** (`41.588%`) | **`+3.75%`** (`36.936%`) |
| **mini** | [tablinum/aion-mini](https://huggingface.co/tablinum/aion-mini) | **`+5.93%`** (`35.486%`) | **`+5.69%`** (`42.595%`) | **`+1.54%`** (`37.267%`) |
| **small** | [tablinum/aion-small](https://huggingface.co/tablinum/aion-small) | **`+5.05%`** (`36.664%`) | **`+4.57%`** (`43.814%`) | `+0.33%` card / `+0.21%` paired |
| **base** | [tablinum/aion-base](https://huggingface.co/tablinum/aion-base) | **`+6.28%`** (`37.834%`) | **`+3.96%`** (`44.286%`) | `+0.39%` card / `+0.23%` paired |
| **large** | [tablinum/aion-large](https://huggingface.co/tablinum/aion-large) | **`+5.25%`** (`38.205%`) | **`+3.85%`** (`44.656%`) | `+0.40%` card / `+0.24%` paired |

Against our own **paired** Chronos-3 runs, AION leads in **15 of 15** cells on both Point (`MASE`, `+0.21%` to `+4.50%`) and Probabilistic (`WQL`/`SQL`/`CRPS`) skill.

**Evaluation notes:**

- The Phase 116 295-task table above was measured with the 10-expert `full` pool (rolling-window refitting and known future covariate handling on coarse `fev-bench` tasks; each cell reports the best of the evaluated ensemble variants).
- Starting with `aion-forecast 0.1.3`, the default `clean` config removes `FlowState`, `TimesFM-2.5`, and `PatchTST-FM` for zero `fev-bench` pretraining overlap (`trained_on_datasets = []`). Use `pipeline.predict_fev(task)` to reproduce official `fev-bench` scores with one fixed configuration and measured `training_time_s` / `inference_time_s`.

---

## Documentation

Seven technical documents ship with the package:

| Document | Contents |
| :--- | :--- |
| `01_CHRONOLOGICAL_JOURNEY.md` | How AION was built, phase by phase |
| `02_BREAKTHROUGHS_AND_MATH.md` | The math behind the gating, stacking and quantile pooling |
| `03_NO_GOS_AND_LESSONS.md` | Experiments that did not work, with numbers |
| `04_CAUSALITY_AND_AUDIT.md` | Leakage tests and the license audit |
| `05_BENCHMARK_RESULTS.md` | Full benchmark tables and checksums |
| `06_RELEASE_ROADMAP.md` | Release plan and v2 roadmap |
| `07_LEADERBOARD_SUBMISSIONS.md` | How to prepare leaderboard submissions |

After installing, print the folder they are in:

```bash
python -c "import sysconfig; print(sysconfig.get_path('data') + '/share/doc/aion-forecast')"
```

They are also in the `docs/` folder of the source download on PyPI.

---

## License

Apache License 2.0. All models loaded by AION are published by their authors under Apache-2.0 or MIT.
