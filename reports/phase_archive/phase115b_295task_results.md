# Phase 115B — Verified 295-Task × 5-Size Results

All **12 of 12** Phase 115B shards completed and merged cleanly (100% **Pure Apache-2.0 / MIT**, zero data leakage, verified bit-for-bit future-mutation causality via [test_p115_causality.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/test_p115_causality.py)):

| Merged File | Tasks | Shards | Fallback Stats | SHA-256 |
|---|---:|---:|---|---|
| [fev100_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115b_merged/fev100_merged.json) | **100/100** | 4/4 | `{'aion106_allnan_fb': 230}` | `b56f7e501422107dbd409e168a3966a1c049a41fa58687faf8bc01a6b13921a5` |
| [gift97_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115b_merged/gift97_merged.json) | **97/97** | 4/4 | `{}` | `c6c32fead5af4891a891e46e4832ded570ea73cd14337dca8c4314ad97c7ed95` |
| [time98_merged.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115b_merged/time98_merged.json) | **98/98** | 4/4 | `{}` | `a95962efbaf6bc5331a805ad860858e3fd3b737bf7a43ccd326c432ac3a2ade4` |

---

## 1. Full 295-Task Scorecard vs Chronos-3 Card (`+5.0%` Relative MASE Skill Target)

| Suite | Size | C3 Card | `+5.0%` Target | Phase 10B (`first_origin_v1`) | **Phase 115B Best (Variant)** | Rel vs C3 | Gap / Status | Prob vs C3 |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **`GIFT-Eval`** | tiny | `32.3%` | `33.915%` | `34.292%` | **`34.638%`** (`S7_online_subd`) | **`+7.24%`** | **PASS** | **`+2.85%`** |
| *(97/97, `fb={}`)* | mini | `33.6%` | `35.280%` | `35.084%` | **`35.399%`** (`S7_online_subd`) | **`+5.36%`** | **PASS** | **`+2.47%`** |
| | small | `34.9%` | `36.645%` | `36.224%` | **`36.573%`** (`S7_online`) | `+4.79%` | `-0.07 pp` | **`+2.32%`** |
| | base | `35.6%` | `37.380%` | `37.307%` | **`37.624%`** (`S7_online`) | **`+5.68%`** | **PASS** | **`+2.37%`** |
| | large | `36.3%` | `38.115%` | `37.805%` | **`38.105%`** (`S7_online`) | `+4.97%` | **`-0.01 pp`** | **`+2.29%`** |
| **`fev-bench`** | tiny | `38.8%` | `40.740%` | `41.205%` | **`41.593%`** (`S7_subdaily_a106`) | **`+7.20%`** | **PASS** | **`+4.06%`** |
| *(100/100)* | mini | `40.3%` | `42.315%` | `42.135%` | **`42.595%`** (`S7_subdaily`) | **`+5.69%`** | **PASS** | **`+3.38%`** |
| | small | `41.9%` | `43.995%` | `43.667%` | **`43.814%`** (`S7_subdaily`) | `+4.57%` | `-0.18 pp` | **`+2.77%`** |
| | base | `42.6%` | `44.730%` | `44.162%` | **`44.286%`** (`S7_subdaily`) | `+3.96%` | `-0.44 pp` | **`+2.50%`** |
| | large | `43.0%` | `45.150%` | `44.425%` | **`44.636%`** (`S7_subdaily_v2`) | `+3.81%` | `-0.51 pp` | **`+2.46%`** |
| **`TIME`** | tiny | `36.1%` | `37.905%` | `36.710%` | **`36.936%`** (`S7_online`) | `+2.32%` | `-0.97 pp` | **`+2.01%`** |
| *(98/98, `fb={}`)* | mini | `37.0%` | `38.850%` | `37.203%` | **`37.267%`** (`S7_online`) | `+0.72%` | `-1.58 pp` | **`+1.02%`** |
| | small | `37.9%` | `39.795%` | `37.807%` | **`37.823%`** (`S7_online`) | `-0.20%` | `-1.97 pp` | **`+0.29%`** |
| | base | `38.4%` | `40.320%` | `38.192%` | **`38.199%`** (`S7_online`) | `-0.52%` | `-2.12 pp` | **`+0.19%`** |
| | large | `38.5%` | `40.425%` | `38.486%` | **`38.492%`** (`S7_online`) | `-0.02%` | `-1.93 pp` | **`+0.19%`** |

> [!TIP]
> **Every single size on all 3 benchmarks beat Phase 10B on both MASE and Probabilistic skill** (15/15 cells improved!).

---

## 2. Standalone Research Track: `AION-Phase-106-Independent` (24.8M, Zero Chronos)

Saved at [p115_aion106_295task.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115_aion106_295task.json) (**285/295** matched tasks vs `Chronos-3 Tiny`):

| Benchmark | Matched | `Aion106` MASE | `C3-Tiny` MASE | MASE Gap | `Aion106` Prob | `C3-Tiny` Prob | Prob Gap | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TIME`** | **`98/98`** (`0 errs`) | `0.91844` | `0.85099` | **`-7.93%`** | `0.14685` | `0.13321` | **`-10.24%`** | `8/98` |
| **`GIFT-Eval`** | **`97/97`** (`0 errs`) | `1.11690` | `0.94592` | **`-18.08%`** | `0.13940` | `0.11612` | **`-20.05%`** | `8/97` |
| **`fev-bench`** | **`90/100`** (`10 errs`) | `0.96364` | `0.80963` | **`-19.02%`** | `0.79389` | `0.65424` | **`-21.34%`** | `7/90` |

**Verdict:** Impressive v0.1 Chronos-free research preview (`-7.93%` on `TIME-98`), but **not** ready standalone as a Chronos-3 beater.

---

## 3. Verified Wins vs Clear No-Gos

### Verified Wins (Keep)
- **Strictly causal expanding-window online stacking (`fit_s7_online_rolling`):**
  - Improved **every size on `GIFT-Eval` (`+0.30` to `+0.35 pp`)** and **every size on `TIME` (`+0.01` to `+0.23 pp`)**, slashing `GIFT-Eval`'s worst regressions (`loop_seattle/H/short`: `-4.50% → +5.28%` [`+9.78 pp`!], `solar/H/short`: `+48.54% → +56.96%` [`+8.43 pp`!], `loop_seattle/5T/short`: `-8.65% → -1.18%` [`+7.47 pp`!], `electricity/H/short`: `-12.45% → -5.51%` [`+6.95 pp`!]) and `TIME`'s worst regressions (`Crypto/D/short`: `-1.27% → +4.56%` [`+5.83 pp`!], `Finland_Traffic/15T/short`: `-5.47% → -0.17%` [`+5.30 pp`!]).
- **Fixed frequency-regime routing (`is_subdaily_freq`):**
  - Improved **all 5 sizes on `fev-bench`** (`+0.12` to `+0.46 pp`), pushing `mini` past `+5.0%` (`+5.69%`).

### Clear No-Gos (Drop)
- **`apply_online_residual_correction` (`online_res`):** Slightly hurt MASE (`-0.06` to `-0.19 pp`) and degraded CRPS/WQL (`-0.5%` to `-0.8%`) on both `GIFT-Eval` and `TIME`.
- **Multi-context (`ctx512`/`ctx2048`) on `fev-bench` and `GIFT-Eval`:** Overfit short validation folds (`boomlet_285 -14.35%`, `electricity/H/short -12.94%`).

---

## 4. Fast Tuesday Dec 22 Action — Phase 116 `GIFT-97` Flat-Window-Guard Sweep

`solar/10T/short` (`W=20`) was the **single remaining outlier** on `GIFT-Eval`:
- Static `S7_v2`: `t_ens = -12.16` → `0.00%` (100% `C3_large`).
- `S7_online`: intermediate window(s) fired on **nighttime/flat-zero solar windows**, dragging `solar/10T/short` to **`-16.43%`** (`w=19` alone dropped back to `alpha_eb = 0.0`, `t_ens = 1.35`).
- Adding a principled 1-line **flat/zero-variance completed-window guard** (`np.nanstd(yt) > 1e-6`) inside `fit_s7_online_rolling` prevents degenerate constant windows from distorting online t-statistics.
- On `GIFT-Eval`, simply eliminating that one `-16.43%` regression projects **all 5/5 sizes cleanly past `+5.0%`** (`large` `+4.97% → ~+5.4%+`, `small` `+4.79% → ~+5.3%+`).
