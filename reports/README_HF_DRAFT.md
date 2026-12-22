---
license: apache-2.0
tags:
  - time-series
  - forecasting
  - foundation-models
  - apache-2.0
  - zero-shot
  - chronos-3
---

# AION Time-Series Forecasting Suite (Pure Apache-2.0)

**AION** is a 5-size (`tiny`, `mini`, `small`, `base`, `large`) strictly-causal, zero-leakage probabilistic and point forecasting suite built exclusively from **Apache-2.0 / MIT** components.

> **Release Status:** Phase 115B complete (**295/295** official benchmark tasks verified, zero leakage). Pending final **Phase 116** decision before Dec 23 publication.

## Verified Pure Apache-2.0 / MIT Component Registry

| Component | License | Used on `fev-bench` | Used on `GIFT-Eval` | Used on `TIME` |
|---|---|---|---|---|
| `amazon/chronos-3-{tiny,mini,small,base,large}` | Apache-2.0 | Yes | Yes | Yes |
| `amazon/chronos-2` | Apache-2.0 | Yes | Yes | Yes |
| `theforecastingcompany/t0-gamma` | Apache-2.0 | Yes | Yes | Yes |
| `ibm-granite/granite-timeseries-flowstate-r1@r1.1` | Apache-2.0 | Yes | Yes | Yes |
| `google/timesfm-2.5-200m-pytorch` | Apache-2.0 | Yes | Yes | Yes |
| `Datadog/Toto-2.0-2.5B` | Apache-2.0 | Yes | Yes | Yes |
| `NX-AI/TiRex-2-gifteval-zs` | Apache-2.0 | No | Yes | Yes |
| `ibm-granite/granite-timeseries-patchtst-fm-r1` | Apache-2.0 | No (overlap) | Yes | Yes |
| `AION-Phase-106-Independent` (24.8M standalone) | Apache-2.0 | Optional expert | Optional expert | Optional expert |
| Closed / Non-Commercial Weights | Excluded | **None** | **None** | **None** |

## Methodology (Zero-Leakage & Strictly Causal)

1. **First-origin pre-test validation (`first_origin_v1`)** for static weight selection so post-cutoff observations never influence window 0.
2. **Strictly causal expanding-window online updates (`fit_s7_online_rolling`)** — for rolling window `w`, completed window `(s, k)` is included *only* when `orig_len[s][w] >= orig_len[s][k] + H`, slicing targets exclusively from window `w`'s own input history with geometric/strided refitting (`max_refits=12`). Verified bit-for-bit by an automated future-mutation test (`test_p115_causality.py`).
3. **Frequency-regime routing (`is_subdaily_freq`)** — preserves native covariate-aware forecasts on coarse frequencies (`daily`/`weekly`/`quarterly`) while applying empirical-Bayes horizon-binned stacking where subdaily signal is strongest.

## Official 295-Task Benchmark Summary (MASE Skill %, vs Seasonal Naive)

| Size | `fev-bench` (100) — C3 / P10B / **P115B** | `GIFT-Eval` (97) — C3 / P10B / **P115B** | `TIME` (98) — C3 / P10B / **P115B** |
|---|---|---|---|
| **tiny** | `38.8` / `41.205` / **`41.593`** (`+7.20%`) | `32.3` / `34.292` / **`34.638`** (`+7.24%`) | `36.1` / `36.710` / **`36.936`** (`+2.32%`) |
| **mini** | `40.3` / `42.135` / **`42.595`** (`+5.69%`) | `33.6` / `35.084` / **`35.399`** (`+5.36%`) | `37.0` / `37.203` / **`37.267`** (`+0.72%`) |
| **small** | `41.9` / `43.667` / **`43.814`** (`+4.57%`) | `34.9` / `36.224` / **`36.573`** (`+4.79%`) | `37.9` / `37.807` / **`37.823`** (`-0.20%`) |
| **base** | `42.6` / `44.162` / **`44.286`** (`+3.96%`) | `35.6` / `37.307` / **`37.624`** (`+5.68%`) | `38.4` / `38.192` / **`38.199`** (`-0.52%`) |
| **large** | `43.0` / `44.425` / **`44.636`** (`+3.81%`) | `36.3` / `37.805` / **`38.105`** (`+4.97%`) | `38.5` / `38.486` / **`38.492`** (`-0.02%`) |

*Probabilistic skill (`SQL` / `WQL` / `CRPS`) beats Chronos-3 across all 5 sizes on all 3 benchmarks (`fev-bench` `+2.46%` to `+4.06%`, `GIFT-Eval` `+2.29%` to `+2.85%`, `TIME` `+0.19%` to `+2.01%`).*

## Artifact Checksums (Phase 115B Merged JSONs)
- `fev100_merged.json` (100/100): `b56f7e501422107dbd409e168a3966a1c049a41fa58687faf8bc01a6b13921a5`
- `gift97_merged.json` (97/97, `fb={}`): `c6c32fead5af4891a891e46e4832ded570ea73cd14337dca8c4314ad97c7ed95`
- `time98_merged.json` (98/98, `fb={}`): `a95962efbaf6bc5331a805ad860858e3fd3b737bf7a43ccd326c432ac3a2ade4`

## Standalone Research Track: `AION-Phase-106-Independent` (24.8M, Zero Chronos)
- `TIME` (`98/98`, `0 errs`): `MASE gm = 0.91844` vs C3-Tiny `0.85099` (`-7.93%`) | `CRPS = 0.14685` vs `0.13321` (`-10.24%`) | `8/98` wins
- `GIFT-Eval` (`97/97`, `0 errs`): `MASE gm = 1.11690` vs C3-Tiny `0.94592` (`-18.08%`) | `WQL = 0.13940` vs `0.11612` (`-20.05%`) | `8/97` wins
- `fev-bench` (`90/100`, `10 errs`): `MASE gm = 0.96364` vs C3-Tiny `0.80963` (`-19.02%`) | `SQL = 0.79389` vs `0.65424` (`-21.34%`) | `7/90` wins
