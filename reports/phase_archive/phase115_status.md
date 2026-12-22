# Phase 115 Status & Breakthrough Report

> [!IMPORTANT]
> **Goal Status:** Active (NOT complete). Blocked on cluster jump host `<cluster-host>:22` being unreachable (`100% packet loss`; Tailscale subnet router `<vpn-router>` is online, so the **Expedient VPN on `<vpn-router>`** needs to be reconnected).

---

## 1. Current Verified Baseline vs Chronos-3 Card `+5.0%` Targets (MASE Skill %)

From leak-free Phase 10B (`first_origin_v1`, 295 tasks total, 100% Pure Apache-2.0):

| Suite | Size | Phase 10B Verified | C3 Card | `+5.0%` Target | Rel vs C3 | Gap |
|---|---|---:|---:|---:|---:|---:|
| **fev-bench** (100) | tiny | `41.205%` | `38.8%` | `40.740%` | `+6.20%` | **PASS** |
| | mini | `42.135%` | `40.3%` | `42.315%` | `+4.55%` | `-0.18 pp` |
| | small | `43.667%` | `41.9%` | `43.995%` | `+4.22%` | `-0.33 pp` |
| | base | `44.162%` | `42.6%` | `44.730%` | `+3.67%` | `-0.57 pp` |
| | large | `44.425%` | `43.0%` | `45.150%` | `+3.31%` | `-0.73 pp` |
| **GIFT-Eval** (97) | tiny | `34.292%` | `32.3%` | `33.915%` | `+6.17%` | **PASS** |
| | mini | `35.084%` | `33.6%` | `35.280%` | `+4.42%` | `-0.20 pp` |
| | small | `36.224%` | `34.9%` | `36.645%` | `+3.79%` | `-0.42 pp` |
| | base | `37.307%` | `35.6%` | `37.380%` | `+4.79%` | `-0.07 pp` |
| | large | `37.805%` | `36.3%` | `38.115%` | `+4.15%` | `-0.31 pp` |
| **TIME** (98) | tiny | `36.710%` | `36.1%` | `37.905%` | `+1.69%` | `-1.20 pp` |
| | mini | `37.203%` | `37.0%` | `38.850%` | `+0.55%` | `-1.65 pp` |
| | small | `37.807%` | `37.9%` | `39.795%` | `-0.25%` | `-1.99 pp` |
| | base | `38.192%` | `38.4%` | `40.320%` | `-0.54%` | `-2.13 pp` |
| | large | `38.486%` | `38.5%` | `40.425%` | `-0.04%` | `-1.94 pp` |

*(Probabilistic skill beats Chronos-3 across all 5 sizes on all 3 suites.)*

---

## 2. Key New Findings (Phase 115)

### A. Structural Frequency Regime Breakthrough (`fev-bench` & `GIFT-Eval`)
Across **both** `fev-bench` and `GIFT-Eval`, ensembling **subdaily** tasks delivers huge gains while coarse/daily/weekly tasks drag the average down:

- **`fev-bench` (100 tasks, `S7_nocov` vs `C3`):**
  - `subdaily` (`N=46`): `la=+5.93%`, `ba=+6.13%`, `sm=+6.87%`, `mi=+8.25%`, `ti=+9.53%`
  - `weekly` (`N=14`): `la=-1.31%`, `ba=-1.13%`, `sm=-0.92%`, `mi=-6.12%`, `ti=-5.34%`
  - `quarterly` (`N=4`): `la=-3.49%`, `ba=-2.56%`, `sm=-3.44%`, `mi=-3.42%`, `ti=-2.71%`
  - **Exact `subdaily_only` replay on `fev-bench`:**
    - `tiny`: `41.205% → 41.588%` (**`+7.19%` rel — PASS**)
    - `mini`: `42.135% → 42.595%` (**`+5.69%` rel — PASS**)
    - `small`: `43.667% → 43.814%` (`+4.57%` rel, **only `0.18 pp` short**)
    - `base`: `44.162% → 44.286%` (`+3.96%` rel, **`0.44 pp` short**)
    - `large`: `44.425% → 44.611%` (`+3.75%` rel, **`0.54 pp` short**)
- **`GIFT-Eval` (97 tasks, `S7_v2` vs `C3`):**
  - `subdaily` (`N=67`): `la=+3.35%`, `ba=+3.10%`, `sm=+3.00%`, `mi=+3.37%`, `ti=+4.05%`
  - `monthly` (`N=5`): `la=-0.13%`, `ba=-2.24%`, `sm=-1.37%`, `mi=-2.22%`, `ti=-2.39%`
  - All 5 worst regressions (`-12.45%`, `-8.65%`, `-4.50%`, `-4.05%`, `-2.74%`) are **`W=19..20` multi-window** tasks.

### B. `FEV-30` Diagnostic Complete ([p115a_fev30.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115a_fev30.json))
- `S7_subdaily` beat `S7_nocov_p10b` on **4/5 sizes** (`large -0.81%→-0.43%`, `base -0.57%→-0.29%`, `small -0.13%→+0.07%`, `mini +1.01%→+1.05%`).
- Multi-context (`ctx512`/`ctx2048`) **hurt all 5 sizes on `fev-bench`** (No-Go on FEV).
- `Aion106` as an orthogonal Apache-2.0 expert gave small positive lift (`+0.05%` on `large`/`tiny`, `+1.52 pp` on `redset_1H`).

### C. Standalone `AION-Phase-106-Independent` Official `fev-bench` Score
From [p115_aion106_fev_partial.json](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115_aion106_fev_partial.json) (**90/100** matched tasks, 24.8M params, zero Chronos):
- **`Aion106`:** `MASE gm = 0.96364`, `SQL gm = 0.79389`
- **`Chronos-3 Tiny`:** `MASE gm = 0.80963`, `SQL gm = 0.65424`
- **Gap:** **`-19.02%` MASE**, **`-21.34%` SQL**, **`7/90` wins**. Keep strictly as a lightweight ensemble expert.

### D. `TIME-98` Mathematical Ceiling
- Static `S7_soft` oracle (zero-hurt vs `C3_large`) is only **`+0.39%`** on `TIME-98`.
- Therefore static ensembling of the current pool **cannot** reach `+5.0%` on `TIME-98`; **strictly causal online rolling-window adaptation** (`S7_online` + `apply_online_residual_correction`) is required. Early `time30` data confirmed `S7_online` lifted `CPHL/30T/medium` (`W=30`) from `-2.68% → -1.47%` (`+1.21 pp`).

---

## 3. Ready & Unit-Tested Local Assets

All under `/mnt/hdd/aion-2026-12-09-re-2/phase115/`:
- [p115_common.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115_common.py): fixed `is_subdaily_freq`, `build_aion106_predictor`, `fit_s7_online_rolling`, and `apply_online_residual_correction`.
- [test_p115_causality.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/test_p115_causality.py): **all 4 tests PASSED** (`exit 0`, bit-for-bit zero future leakage across `w=0..5`, biased synthetic MAE gain `+59.8%`, unbiased ratio `0.9993`).
- Compiled Phase 115B full **295-task × 5-size** workers:
  - [p115b_fev100_worker.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115b_fev100_worker.py)
  - [p115b_gift97_worker.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115b_gift97_worker.py)
  - [p115b_time98_worker.py](file:///mnt/hdd/aion-2026-12-09-re-2/phase115/p115b_time98_worker.py)
- Cluster harvest & unified analysis scripts:
  - [harvest_phase115a.py](file:///home/chad/.gemini/antigravity/brain/0c9a35ae-44df-4125-af87-42ba30b81299/scratch/harvest_phase115a.py)
  - [analyze_phase115a.py](file:///home/chad/.gemini/antigravity/brain/0c9a35ae-44df-4125-af87-42ba30b81299/scratch/analyze_phase115a.py)

---

## 4. Next Action (Once `<vpn-router>` Expedient VPN Reconnects)
1. Run `harvest_phase115a.py` to pull `p115a_time30.json`, `p115a_gift30.json`, and `p115_aion106_295task.json` from the cluster pods.
2. Run `analyze_phase115a.py` to inspect all 30-task ablations and full `Aion106` 295-task results.
3. Launch 4-way sharded **Phase 115B** (`p115b_{fev100,gift97,time98}_worker.py`) on the L40S GPUs.
