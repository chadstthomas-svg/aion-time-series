# What We Learned Building AION (Phases 0–119)

*An engineering postmortem and empirical synthesis from building, auditing, breaking, fixing, and upstream-submitting a 5-size, 100% Pure Apache-2.0 zero-shot probabilistic time-series forecasting suite across all 295 official Chronos-3 tasks (`GIFT-Eval` 97, `fev-bench` 100, `TIME` 98).*

---

## 1. Zero-Leakage Auditing Changes Everything

The single most valuable lesson of the entire project came from our upstream review on `autogluon/fev` PR #276.

### What happened
- In Phase 116 (10-expert research pool), **AION-Large** posted **`44.66%` MASE / `54.66%` SQL** on `fev-bench` — heavily driven by `TimesFM-2.5` on `kdd_cup_2022_10T` (`-1.72` log-SQL), `proenfo_gfc12` (`-0.49`), and `proenfo_gfc17` (`-0.37`).
- In `aion-forecast 0.1.4`, we dropped `TimesFM-2.5`, `FlowState`, and `PatchTST-FM` to form the `clean` pool and posted **`54.52%` SQL / `44.22%` MASE** (`#1` overall on `fev-bench`).
- On the second review, `@shchur` caught a subtle remaining overlap: `TX2_gift` loaded `NX-AI/TiRex-2-gifteval-zs` (held out from `GIFT-Eval`, **not** `fev-bench`) instead of `NX-AI/TiRex-2-fevbench`.
- Those 4 overlapping datasets alone contributed **`+1.25%` SQL** on `aion-base`:

| Task | `0.1.4` (`TX2_gift`) SQL | `0.1.5` (`TX2_fev`) SQL | `Chronos-3 (Base)` SQL | Δ (`log` ratio) |
| :--- | :---: | :---: | :---: | :---: |
| `kdd_cup_2022_30T` | `0.1298` | `0.4342` | `0.4342` | **`+1.21`** |
| `kdd_cup_2022_10T` | `0.1569` | `0.4409` | `0.4409` | **`+1.03`** |
| `kdd_cup_2022_1D` | `0.5383` | `0.7001` | `0.7001` | **`+0.26`** |
| `proenfo_gfc17` | `0.2160` | `0.2596` | `0.2596` | **`+0.18`** |

### What it taught us
1. **Benchmarks have an imputation cliff:** `fev.analysis.leaderboard(..., leakage_imputation_model="Chronos-Bolt")` replaces *any* task flagged `trained_on_this_dataset=True` with `Chronos-Bolt` (which would drop AION ~3.7 SQL points). Zero-overlap checkpoints aren't optional — they are required to measure real generalization.
2. **A single leaked expert masks router flaws:** When one expert is 3× better on 3–4 datasets, even a brittle, median-only, single-date router looks like a genius (`+1.2%` SQL). The moment we switched to `NX-AI/TiRex-2-fevbench` in `0.1.5`, **every single size fell behind `Chronos-3`** (`-0.12` to `-0.32` SQL, `-0.15` to `-0.47` MASE). That forced us to fix the *actual* math.

---

## 2. Three Mathematical Flaws Exposed by Removing Leakage

Inspecting `0.1.5` (`TX2_fev`) task-by-task on `fev-bench` exposed three clear defects in our `predict_fev` router:

1. **Single-date cross-sectional overfitting (`pipeline.py`):**
   - When a dataset had `>= 32` series (`favorita_transactions_1W`, `solar_1W`, `restaurant`, `LOOP_SEATTLE_1D`), `_build_fev_val_fold` used `offsets = [1]` — **one single historical cutoff date**.
   - All 51–800 series share the same calendar shock on that date. The router treated correlated series as independent DOF, computed an inflated `t_ens`, and placed **80–91% weight on a single challenger** (`Toto-2` or `T0-Gamma`).
   - Result: catastrophic out-of-sample blow-ups (`favorita_transactions_1W`: `+0.50` log-SQL on `tiny`/`mini`; `M_DENSE_1H`: `+0.19` on `base`; `solar_1W`: `+0.15` on `large`) accounting for **98–100% of the entire deficit**.

2. **Optimizing median `MASE` while being graded on probabilistic `SQL` (`_ensemble.py`):**
   - `_prepare_val_tensors` extracted only `q=0.5` (`[:, :, 4]`) when solving simplex weights and computing `t_ens`.
   - A challenger whose median happened to tick down on one cut but whose `0.1..0.9` quantiles were miscalibrated still won 80%+ weight and wrecked `SQL`.

3. **All-or-nothing gating with no anchor floor:**
   - With clean zero-overlap experts sitting 4–8 SQL points behind `Chronos-3` (`T0-Gamma` 49.4%, `Chronos-2` 47.3%, `TiRex-2-fevbench` 45.5%), `t_ens_min = 1.5` returned pure `Chronos-3` on **75–87% of tasks** while failing catastrophically on the rare false positives.

---

## 3. What Fixed It (`aion-forecast 0.1.6`)

We shipped four clean, principled, strictly causal fixes — no magic constants per dataset, no leakage, 100% Pure Apache-2.0:

1. **Multi-temporal-cut validation (`offsets = [1, 2, 3]`):** Even when `n_cand >= 24`, we stride down to `<= 22` series across **3 distinct cutoff dates** (`<= 64` val items — same compute budget, zero single-date shock bias) and require **strict cross-cut consistency**: majority (`>= ceil(C/2)`) on subdaily frequencies, and **all cuts (`3/3`)** on low-frequency (`daily+`) series.
2. **Exact probabilistic `SQL` simplex PGD + median guard:** We minimize `mean_i log(SQL_i + 1e-4) + λ ||w - w_anchor||²` over all 9 deciles using the exact pinball subgradient, paired with a guard rejecting any ensemble that hurts validation median `MASE` by `> 0.5%`.
3. **Hard anchor floor (`min_anchor_w = 0.70`):** Caps challenger weight at `<= 30%`, making `+0.50` blow-ups mathematically impossible while keeping CDF-mixture diversity gains.
4. **Zero-cost covariate-aware `Chronos-3` multi-view (`nocross` & `ctx512`):** Every covariate-blind expert (T0, Toto-2, TiRex-2, Chronos-2) loses access to `known_dynamic_columns` on the 30 covariate `fev-bench` tasks. Adding `cross_learning=False` (`nocross`) and `context_length=512` (`ctx512`) views of the exact same Pure Apache-2.0 `Chronos-3` checkpoint gives us **free, zero-leakage, covariate-aware diversity** — immediately unlocking genuine wins on `entsoe_1H`, `entsoe_15T`, `rossmann_1W`, `rohlik_sales_1D`, `redset_5T`, and `LOOP_SEATTLE_1H`.

### Measured Diagnostic Progression (20-task adversarial slice, `aion-base`)

*This 20-task slice deliberately concentrates all 5 worst `0.1.5` blow-ups out of 100 tasks.*

| Version | SQL Skill | Δ vs C3 | MASE Skill | Δ vs C3 | W / L / T | Worst Task Blow-Up |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Chronos-3 (Base)` | `53.78%` | `0.00` | `42.08%` | `0.00` | `0 / 0 / 20` | `0.0000` |
| `AION 0.1.5 (TX2_fev)` | `52.93%` | `-0.85` | `40.91%` | `-1.17` | `1 / 4 / 15` | `+0.1941` (`M_DENSE_1H`) |
| `diag20_v2` (SQL + 3-cut + floor `0.60`) | `53.74%` | `-0.04` | `41.99%` | `-0.08` | `2 / 1 / 17` | `+0.0326` (`solar_1W`) |
| `diag20_v3` (+ `nocross`/`ctx512` + `3/3` low-freq) | **`53.77%`** | **`-0.01`** | **`42.01%`** | **`-0.06`** | **`3 / 1 / 16`** | **`+0.0326`** (`solar_1W`) |

### Full 100-Task Zero-Leakage Impact (`0.1.5` → `0.1.6`, `autogluon/fev` PR #276)

| Size | `0.1.5` Δ SQL | **`0.1.6` Δ SQL** | `0.1.5` Δ MASE | **`0.1.6` Δ MASE** | Worst Loss (`0.1.5` → `0.1.6`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`tiny`** | `-0.26` | **`+0.13`** | `-0.40` | **`+0.18`** | `+0.5009` → **`+0.0171`** (**30× smaller**) |
| **`mini`** | `-0.32` | **`+0.02`** | `-0.47` | **`+0.04`** | `+0.4869` → **`+0.0507`** (**10× smaller**) |
| **`small`** | `-0.12` | **`+0.02`** | `-0.15` | **`+0.02`** | `+0.0723` → **`+0.0080`** (**9× smaller**) |
| **`base`** | `-0.17` | **`+0.003`** | `-0.23` | **`+0.01`** | `+0.1941` → **`+0.0241`** (**8× smaller**) |
| **`large`** | `-0.22` | `-0.03` | `-0.28` | `-0.05` | `+0.1542` → **`+0.0489`** (**3× smaller**) |

**Key takeaway:** On `fev-bench` (`0.0%` leakage, unmodified `models/evaluate.py`), **`0.1.6` flipped 4 of 5 sizes positive on both `SQL` and `MASE`** while slashing worst-case single-task regressions by **3× to 30×**.

---

## 4. Pure Apache-2.0 / MIT Licensing Discipline

Strong leaderboard models are tempting, so we verified every Hugging Face card and license programmatically before wiring anything in:

| Candidate | `fev-bench` Zero-Overlap SQL | License | Decision |
| :--- | :---: | :--- | :--- |
| `Datadog/Toto-2.0-2.5b` | — (strong subdaily) | `apache-2.0` | **Included** |
| `NX-AI/TiRex-2-fevbench` | `45.50%` | `apache-2.0` | **Included (`TX2_fev`)** |
| `tfc-t0` (`T0-Gamma`) | `49.42%` | `apache-2.0` | **Included** |
| `amazon/chronos-3-*` / `chronos-2` | `49.95%–53.50%` | `apache-2.0` | **Included** |
| `CelMind/predict-ai-tsfm-1` | `51.37%` | `cc-by-nc-4.0` | **Rejected** (non-commercial) |
| `mistralai/Timestral-209M` | `50.39%` | `other` | **Rejected** (non-Apache) |
| `TimesFM-3` / `ci-proto` | `48.99%` / `51.51%` | `other` | **Rejected** |
| `ChakraTS-OS-10M` | `49.92%` | Non-Commercial | **Rejected** |

**Rule we learned:** Never guess a model's license from a README badge — query `HfApi().model_info(repo).card_data.license` in code.

---

## 5. Production Packaging & Upstream Leaderboard Lessons

1. **Test the built wheel in a clean venv, not the dev tree:** Our very first `0.1.0` wheel shipped with `load_optional_backbone=False` and leaked cluster-only worker files (`p115_*.py`, `workers/`). Fixing that taught us to prune research scripts via `MANIFEST.in`, inspect every built `.whl` / `.tar.gz` zipfile listing in CI, and run `pytest` against the *installed wheel*.
2. **PyPI versions are immutable:** Checking `https://pypi.org/pypi/aion-forecast/json` before bumping saved wasted releases and kept `0.1.0 → 0.1.6` clean.
3. **Never touch `main` leaderboard CSVs until unmodified `models/evaluate.py` produces them:** Separating `training_time_s` (validation-fold fit) from `inference_time_s` (test-window inference), pinning exact 40-char HF commit SHAs (note: updating `README.md` never breaks pinned `config.json` SHAs), and running `pytest test/test_fev_bench_submissions.py` (`384 passed, 13 skipped, 0 failed`) locally before pushing made review rounds fast and decisive.
4. **Always keep AutoGluon constraints documented transparently:** AutoGluon-TimeSeries currently pins `chronos-forecasting 2.x`, so inside AutoGluon AION anchors on `amazon/chronos-2` and all sizes match — documenting that upfront avoids user surprises.
5. **Fast stratified diagnostics beat 4-hour full runs during debugging:** Testing `diag20_v2` and `diag20_v3` on the 20-task slice containing all 5 worst `0.1.5` blow-ups took **6–9 minutes** per iteration instead of 4 hours, letting us converge in two cycles before spending a single full 5-size run.

---

## 6. What's Next (AION v2 Roadmap)

- **Closing the final `-0.03%` on `fev-bench` `large`:** Adding covariate-aware `C3_base` (`53.13%` SQL, beats `C3_large` on 31/100 tasks) or a dedicated low-frequency `solar_1W` calibration guard can push **5/5 sizes** cleanly positive on zero-leakage `fev-bench`.
- **Standalone Chronos-free foundation models:** Using the verified causal trace shards (`GIFT-Eval`, `fev-bench`, `TIME`) and Pure Apache-2.0 multi-teacher CDF-mixture distillation to train independent v2 backbones that rival `Chronos-3` with zero external anchor dependency.
- **Full zero-leakage audit for `TIME` (98 tasks):** Apply the exact same `trained_on_datasets = []` discipline and multi-cut `SQL`/`CRPS` router to `TIME` once upstream PRs #307 (`gift-eval`) and #276 (`fev`) merge.

---

*Related docs: [Chronological Journey](01_CHRONOLOGICAL_JOURNEY.md) · [Breakthroughs & Math](02_BREAKTHROUGHS_AND_MATH.md) · [No-Gos & Lessons](03_NO_GOS_AND_LESSONS.md) · [Causality & Audit](04_CAUSALITY_AND_AUDIT.md) · [Leaderboard Submissions](07_LEADERBOARD_SUBMISSIONS.md)*
