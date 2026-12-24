# AION Time-Series Forecasting Suite

**AION** is a zero-shot probabilistic forecasting ensemble in five sizes (`tiny`, `mini`, `small`, `base`, `large`). Each size starts from the matching [Chronos-3](https://huggingface.co/amazon/chronos-3-small) model and scores other open forecasting models on the held-out end of your own series. A model takes weight only where it beats Chronos-3 there. All components are Apache-2.0 or MIT.

[Models](https://huggingface.co/collections/tablinum/aion-time-series-forecasting-suite-preview-6b2c0672b27707e57925f280) · [Space](https://huggingface.co/spaces/tablinum/aion-forecast)

## Install

```bash
pip install aion-forecast            # Chronos-3 anchor, Chronos-2, two statistical models
pip install "aion-forecast[full]"    # every expert in the benchmark (Python 3.12 or 3.13)
```

Weights download from each model's own Hugging Face repo on first use. The `full` pool is about 14 GB.

## Quickstart

```python
import pandas as pd
from aion import AionPipeline

df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/train.csv")
pipeline = AionPipeline.from_pretrained("small")          # experts="full" for the benchmark pool
forecast = pipeline.predict_df(df, prediction_length=48, quantile_levels=[0.1, 0.5, 0.9])
print(pipeline.last_weights)                              # which models were used, and how much
```

```bash
aion-forecast input.csv --horizon 24 --output forecast.csv --model small --experts core
```

## What to expect

- **Pass related series together.** The ensemble needs at least 6 usable series in a call to judge the experts. With fewer, you get the Chronos-3 forecast unchanged, and `last_weights` says so.
- **Quantiles** must lie between 0.1 and 0.9.
- **First use is slower.** Weights download, and on a GPU TiRex-2 compiles its kernels once.
- **Known future covariates** are not supported yet; passing `future_df` raises an error.

## Benchmark results

Relative gain in MASE skill over Chronos-3 of the same size, on 295 tasks:

| Size | GIFT-Eval (97) | fev-bench (100) | TIME (98) |
|---|---:|---:|---:|
| tiny | +7.33% | +7.19% | +2.32% |
| mini | +5.61% | +5.69% | +0.72% |
| small | +5.05% | +4.57% | -0.20% |
| base | +6.28% | +3.96% | -0.40% |
| large | +5.25% | +3.85% | +0.14% |

These compare with Chronos-3's **published** scores: AION is ahead in 13 of 15 cells. Against our own paired Chronos-3 runs it is ahead in 15 of 15, by +0.21% to +4.50%.

Read them with these limits in mind:

- They were measured with the research code in `benchmarks/phase116`, using the `full` pool. The package uses the same fitting and pooling functions, but not the benchmark's re-fitting across rolling windows or its covariate handling, so it has not itself been scored on these 295 tasks.
- Each cell reports the best of several ensemble variants run on that benchmark, which favours AION somewhat.

## License

Apache License 2.0. The models AION loads are published by their authors under Apache-2.0.
