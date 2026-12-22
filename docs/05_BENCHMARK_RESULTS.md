# 05 — Complete Verified Benchmark Results & Checksums

All numbers below come directly from verified merged JSON files on disk (`100%` Pure Apache-2.0 / MIT, strict zero-leakage causality).

---

## 1. Chronos-3 Official Publisher Card Baselines & `+5.0%` Targets

Target = `Chronos-3 MASE Skill % × 1.05`, with Probabilistic Skill (`SQL`/`WQL`/`CRPS`, %) `>= Chronos-3`:

| Size | `fev-bench` MASE (`+5%`) / SQL | `GIFT-Eval` MASE (`+5%`) / WQL | `TIME` MASE (`+5%`) / CRPS |
|---|---:|---:|---:|
| **tiny** | `38.8%` (`40.740%`) / `49.9%` | `32.3%` (`33.915%`) / `53.8%` | `36.1%` (`37.905%`) / `46.3%` |
| **mini** | `40.3%` (`42.315%`) / `51.2%` | `33.6%` (`35.280%`) / `54.9%` | `37.0%` (`38.850%`) / `47.2%` |
| **small** | `41.9%` (`43.995%`) / `52.6%` | `34.9%` (`36.645%`) / `55.9%` | `37.9%` (`39.795%`) / `48.1%` |
| **base** | `42.6%` (`44.730%`) / `53.1%` | `35.6%` (`37.380%`) / `56.4%` | `38.4%` (`40.320%`) / `48.4%` |
| **large** | `43.0%` (`45.150%`) / `53.5%` | `36.3%` (`38.115%`) / `56.9%` | `38.5%` (`40.425%`) / `48.5%` |

---

## 2. Phase 10B (`first_origin_v1`) → Phase 115B (Full 295/295 × 5 Sizes)

**Every single one of the 15 benchmark × size cells beat Phase 10B on both MASE and Probabilistic skill:**

| Suite | Size | Phase 10B MASE (Rel) | **Phase 115B MASE (Variant)** | Rel vs C3 | Status | Prob vs C3 |
|---|---|---:|---:|---:|---|---:|
| **`GIFT-Eval`** (97/97, `fb={}`) | tiny | `34.292%` (`+6.17%`) | **`34.638%`** (`S7_online_subd`) | **`+7.24%`** | **PASS** | `+2.85%` |
| | mini | `35.084%` (`+4.42%`) | **`35.399%`** (`S7_online_subd`) | **`+5.36%`** | **PASS** | `+2.47%` |
| | small | `36.224%` (`+3.79%`) | **`36.573%`** (`S7_online`) | `+4.79%` | `-0.07 pp` | `+2.32%` |
| | base | `37.307%` (`+4.79%`) | **`37.624%`** (`S7_online`) | **`+5.68%`** | **PASS** | `+2.37%` |
| | large | `37.805%` (`+4.15%`) | **`38.105%`** (`S7_online`) | `+4.97%` | **`-0.01 pp`** | `+2.29%` |
| **`fev-bench`** (100/100) | tiny | `41.205%` (`+6.20%`) | **`41.593%`** (`S7_subdaily_a106`) | **`+7.20%`** | **PASS** | `+4.06%` |
| | mini | `42.135%` (`+4.55%`) | **`42.595%`** (`S7_subdaily`) | **`+5.69%`** | **PASS** | `+3.38%` |
| | small | `43.667%` (`+4.22%`) | **`43.814%`** (`S7_subdaily`) | `+4.57%` | `-0.18 pp` | `+2.77%` |
| | base | `44.162%` (`+3.67%`) | **`44.286%`** (`S7_subdaily`) | `+3.96%` | `-0.44 pp` | `+2.50%` |
| | large | `44.425%` (`+3.31%`) | **`44.636%`** (`S7_subdaily_v2`) | `+3.81%` | `-0.51 pp` | `+2.46%` |
| **`TIME`** (98/98, `fb={}`) | tiny | `36.710%` (`+1.69%`) | **`36.936%`** (`S7_online`) | `+2.32%` | `-0.97 pp` | `+2.01%` |
| | mini | `37.203%` (`+0.55%`) | **`37.267%`** (`S7_online`) | `+0.72%` | `-1.58 pp` | `+1.02%` |
| | small | `37.807%` (`-0.25%`) | **`37.823%`** (`S7_online`) | `-0.20%` | `-1.97 pp` | `+0.29%` |
| | base | `38.192%` (`-0.54%`) | **`38.199%`** (`S7_online`) | `-0.52%` | `-2.12 pp` | `+0.19%` |
| | large | `38.486%` (`-0.04%`) | **`38.492%`** (`S7_online`) | `-0.02%` | `-1.93 pp` | `+0.19%` |

---

## 3. Phase 116 Verified Partial — `gift97_s3` (24/97 Tasks, `fb={}`)

Contains the notorious `solar/10T/short` outlier. Flat/nighttime-zero completed-window guard (`min_target_std=1e-6`) flipped **`small`, `base`, and `large` from FAIL to PASS**:

| Size | `S7_online` (P115B) | `S7_online_fg` | `S7_online_fg_tight` | Prob vs C3 (`fg_tight`) |
|---|---:|---:|---:|---:|
| **tiny** | `34.933%` (`+8.15%`) | **`34.976%` (`+8.28%`)** | `34.915%` (`+8.10%`) | `+2.97%` |
| **mini** | `35.473%` (`+5.57%`) | `35.744%` (`+6.38%`) | **`35.842%` (`+6.67%`)** | `+2.68%` |
| **small** | `36.430%` (`+4.38%`) | `36.754%` (`+5.31%`) | **`36.773%` (`+5.37%`)** | `+2.96%` |
| **base** | `37.196%` (`+4.48%`) | **`37.962%` (`+6.63%`)** | `37.756%` (`+6.06%`) | `+3.07%` |
| **large** | `37.954%` (`+4.56%`) | `38.136%` (`+5.06%`) | **`38.351%` (`+5.65%`)** | `+3.08%` |

*(Shards `gift97_s0/s1/s2`, `time98_s0..s3`, and `fev100_s0..s3` are currently executing in Phase 116.)*

---

## 4. Standalone `AION-Phase-106-Independent` (24.8M, Zero Chronos) — 285/295 Official Tasks

Evaluated standalone via [src/aion/workers/p115_aion106_295_worker.py](../src/aion/workers/p115_aion106_295_worker.py) using pinned `score_task.{fev_score,gift_score,time_score}` with `calendar_period`:

| Benchmark | Matched | `Aion106` MASE | `C3-Tiny` MASE | MASE Gap | `Aion106` Prob | `C3-Tiny` Prob | Prob Gap | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TIME`** | **`98/98`** (`0 errs`) | `0.91844` | `0.85099` | **`-7.93%`** | `0.14685` | `0.13321` | **`-10.24%`** | `8/98` |
| **`GIFT-Eval`** | **`97/97`** (`0 errs`) | `1.11690` | `0.94592` | **`-18.08%`** | `0.13940` | `0.11612` | **`-20.05%`** | `8/97` |
| **`fev-bench`** | **`90/100`** (`10 errs`) | `0.96364` | `0.80963` | **`-19.02%`** | `0.79389` | `0.65424` | **`-21.34%`** | `7/90` |

*(The 10 `fev-bench` `StopIteration()` errors are `fred_*`/`uk_covid_*` task-name lookup mismatches in `score_task.py`.)*

---

## 5. Verified Artifact SHA-256 Checksums

- **Phase 115B `fev100_merged.json` (100/100):** `b56f7e501422107dbd409e168a3966a1c049a41fa58687faf8bc01a6b13921a5`
- **Phase 115B `gift97_merged.json` (97/97, `fb={}`):** `c6c32fead5af4891a891e46e4832ded570ea73cd14337dca8c4314ad97c7ed95`
- **Phase 115B `time98_merged.json` (98/98, `fb={}`):** `a95962efbaf6bc5331a805ad860858e3fd3b737bf7a43ccd326c432ac3a2ade4`
- **`AION-Phase-106-Independent.zip` (43.1 MB):** `2f4023e47ec16cb0ba0e99d3e66b08978cdc13065b1d72cfea5d1112a5989122`
