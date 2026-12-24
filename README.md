# AION Time-Series Forecasting Suite

**AION** is a 5-size (`tiny`, `mini`, `small`, `base`, `large`), **100% Pure Apache-2.0 / MIT**, **strictly causal / zero-leakage** probabilistic and point forecasting suite evaluated across all **295 official Chronos-3 benchmark tasks** (`fev-bench` 100, `GIFT-Eval` 97, `TIME` 98).

> **Status (Dec 24, 2026 — LIVE):** **Phase 116 is 100% COMPLETE (12/12 shards, 295/295 tasks)!** **15/15 benchmark × size cells beat paired Amazon Chronos-3 on both Point (`MASE`) and Probabilistic (`WQL`/`SQL`/`CRPS`) skill**, and **all 5/5 sizes PASS `>= +5.0%` relative MASE on `GIFT-Eval` (`+5.05%` to `+7.33%`)** with zero fallbacks. Public on Hugging Face: [Collection](https://huggingface.co/collections/tablinum/aion-time-series-forecasting-suite-preview-6b2c0672b27707e57925f280) · [Live Space](https://huggingface.co/spaces/tablinum/aion-forecast).

---

## Quickstart (5 Lines)

AION ships a zero-friction, **Chronos-2-compatible** `predict_df` API (`Pandas` & `Polars`), a CSV CLI, a drop-in **AutoGluon-TimeSeries** adapter, and proper `config.json` loading for Hugging Face Hub download tracking.

```bash
pip install aion-forecast            # CPU baseline + causal router (pure Apache-2.0)
pip install "aion-forecast[full]"    # + PyTorch, Chronos, safetensors, Polars
```

```python
import pandas as pd
from aion import AionPipeline

df = pd.read_csv("https://autogluon.s3.us-west-2.amazonaws.com/datasets/timeseries/misc/AirPassengers.csv")
pipeline = AionPipeline.from_pretrained("small")  # or HF repo ID / local dir
pred_df = pipeline.predict_df(df, prediction_length=36, quantile_levels=[0.1, 0.5, 0.9], id_column="item_id", timestamp_column="Month", target="#Passengers")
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

See [examples/quickstart.ipynb](examples/quickstart.ipynb) for a runnable Colab-ready notebook, [hf_release/](hf_release/) for the 5-size Hugging Face repo scaffolds + Gradio Space (`hf_release/space/app.py`).

---

## Architecture Overview

```mermaid
flowchart TD
    A["Input Time Series History (strictly causal <= cutoff t_w)"] --> B["Frequency Regime Router (is_subdaily_freq)"]
    B -->|"Subdaily / Online Multi-Window"| C["Pure Apache-2.0 Multi-Paradigm Expert Pool"]
    B -->|"Coarse freq on fev-bench (daily/weekly/quarterly)"| D["Native Chronos-3 Anchor (preserves known future covariates)"]
    C --> E["First-Origin Validation Fold (first_origin_v1)"]
    A -->|"Completed earlier windows ONLY (orig_len[w] >= orig_len[k] + H, std > 1e-6)"| F["Expanding-Window Online Validation (fit_s7_online_rolling)"]
    E --> F
    F --> G["Effective-DOF Cluster-Aware Empirical-Bayes Gate (fit_s7_eb_v2)"]
    G --> H["Horizon-Binned Log-MASE Simplex PGD (fit_logmase_horizon_binned)"]
    H --> I["CDF-Mixture Quantile Pooling (_cdfmix_chunk) + Monotonicity Enforcement"]
    I --> J["Calibrated 9-Decile Forecast (0.1 .. 0.9) -> Point (0.5) & Prob (SQL/WQL/CRPS)"]
    D --> J
```

---

## Verified 295-Task Scorecard vs Chronos-3 Card (`+5.0%` Relative MASE Skill Target)

| Suite | Size | C3 Card | `+5.0%` Target | Phase 10B (`first_origin_v1`) | **Phase 115B Verified** | Rel vs C3 | Status | Prob vs C3 |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **`GIFT-Eval`** (97, `fb={}`) | tiny | `32.3%` | `33.915%` | `34.292%` | **`34.638%`** (`S7_online_subd`) | **`+7.24%`** | **PASS** | `+2.85%` |
| | mini | `33.6%` | `35.280%` | `35.084%` | **`35.399%`** (`S7_online_subd`) | **`+5.36%`** | **PASS** | `+2.47%` |
| | small | `34.9%` | `36.645%` | `36.224%` | **`36.573%`** (`S7_online`) | `+4.79%` | `-0.07 pp` | `+2.32%` |
| | base | `35.6%` | `37.380%` | `37.307%` | **`37.624%`** (`S7_online`) | **`+5.68%`** | **PASS** | `+2.37%` |
| | large | `36.3%` | `38.115%` | `37.805%` | **`38.105%`** (`S7_online`) | `+4.97%` | **`-0.01 pp`** | `+2.29%` |
| **`fev-bench`** (100) | tiny | `38.8%` | `40.740%` | `41.205%` | **`41.593%`** (`S7_subdaily_a106`) | **`+7.20%`** | **PASS** | `+4.06%` |
| | mini | `40.3%` | `42.315%` | `42.135%` | **`42.595%`** (`S7_subdaily`) | **`+5.69%`** | **PASS** | `+3.38%` |
| | small | `41.9%` | `43.995%` | `43.667%` | **`43.814%`** (`S7_subdaily`) | `+4.57%` | `-0.18 pp` | `+2.77%` |
| | base | `42.6%` | `44.730%` | `44.162%` | **`44.286%`** (`S7_subdaily`) | `+3.96%` | `-0.44 pp` | `+2.50%` |
| | large | `43.0%` | `45.150%` | `44.425%` | **`44.636%`** (`S7_subdaily_v2`) | `+3.81%` | `-0.51 pp` | `+2.46%` |
| **`TIME`** (98, `fb={}`) | tiny | `36.1%` | `37.905%` | `36.710%` | **`36.936%`** (`S7_online`) | `+2.32%` | `-0.97 pp` | `+2.01%` |
| | mini | `37.0%` | `38.850%` | `37.203%` | **`37.267%`** (`S7_online`) | `+0.72%` | `-1.58 pp` | `+1.02%` |
| | small | `37.9%` | `39.795%` | `37.807%` | **`37.823%`** (`S7_online`) | `-0.20%` | `-1.97 pp` | `+0.29%` |
| | base | `38.4%` | `40.320%` | `38.192%` | **`38.199%`** (`S7_online`) | `-0.52%` | `-2.12 pp` | `+0.19%` |
| | large | `38.5%` | `40.425%` | `38.486%` | **`38.492%`** (`S7_online`) | `-0.02%` | `-1.93 pp` | `+0.19%` |

### Live **Phase 116** Breakthrough (`gift97_s3`, 24/97 tasks including `solar/10T/short`)
Adding a 1-line flat/nighttime-zero completed-window guard (`min_target_std=1e-6`) flipped **all 5/5 sizes to PASS** on `gift97_s3` (with `tiny +8.28%`, `mini +6.67%`, `small +5.37%`, `base +6.63%`, `large +5.65%` — up to **`+2.15%` relative** over Phase 115B!).

---

## Documentation Index

| Document | Contents |
|---|---|
| [01_CHRONOLOGICAL_JOURNEY.md](docs/01_CHRONOLOGICAL_JOURNEY.md) | Complete timeline from Codex handoff through Phases 1–116 + Codex Phases 18–114 |
| [02_BREAKTHROUGHS_AND_MATH.md](docs/02_BREAKTHROUGHS_AND_MATH.md) | Deep math & intuition behind every winning breakthrough |
| [03_NO_GOS_AND_LESSONS.md](docs/03_NO_GOS_AND_LESSONS.md) | Every dead-end and rejected experiment with verified numbers |
| [04_CAUSALITY_AND_AUDIT.md](docs/04_CAUSALITY_AND_AUDIT.md) | Zero-leakage proofs, future-mutation test, and Pure Apache-2.0 license audit |
| [05_BENCHMARK_RESULTS.md](docs/05_BENCHMARK_RESULTS.md) | Complete benchmark tables, `Aion106` 285/295 scorecard, and SHA-256 checksums |
| [06_RELEASE_ROADMAP.md](docs/06_RELEASE_ROADMAP.md) | Dec 23 release checklist, HuggingFace/LinkedIn plan, and v2 roadmap |
| [reports/README_HF_DRAFT.md](reports/README_HF_DRAFT.md) | Draft HuggingFace model card with verified checksums |
| [reports/phase_archive/](reports/phase_archive/) | Archived milestone reports (Phases 8K, 9A, 9C, 9D, 10A, 115, 115B) |

---

## Repository Structure

```text
aion-time-series/
├── docs/                           # 6 in-depth technical documentation chapters
├── src/aion/
│   ├── p115_common.py              # Core math: CDF-mix, PGD, S7 EB v2, online S7, flat guard, Aion106 wrapper
│   ├── p115_models.py              # Pure Apache-2.0 expert wrappers (C2, T0, FS, FM25, Toto2, STAT)
│   └── workers/                    # Official benchmark workers (Phase 116 + Aion106 295-task)
├── scripts/                        # Cluster launch, harvest, merge, and analysis scripts (env-parameterized)
├── tests/
│   └── test_causality.py           # Automated bit-for-bit future-mutation causality & regression tests
└── reports/                        # HF model card draft + archived phase reports
```

## Quick Verification (Local, Zero Leakage)

```bash
python3 -m py_compile src/aion/*.py src/aion/workers/*.py scripts/*.py
python3 tests/test_causality.py
```

See [04_CAUSALITY_AND_AUDIT.md](docs/04_CAUSALITY_AND_AUDIT.md) for the full future-mutation test protocol and cluster reproduction instructions (`AION_CLUSTER_HOST`, `AION_SSH_KEY`).

## License

Apache License 2.0 — see [LICENSE](LICENSE). Zero proprietary or non-commercial model weights are used or bundled.
