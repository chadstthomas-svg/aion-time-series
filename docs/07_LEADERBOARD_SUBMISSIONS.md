# Leaderboard Submission Guide

> **Note:** this is a working guide for submissions that have not been made yet. The GitHub repository it mentions is not public at the time of this release.

This guide documents how to get all 5 **AION** models (`tablinum/aion-{tiny,mini,small,base,large}`) listed on the official community leaderboards and indexed by Hugging Face Evaluations.

---

## 1. Export PR-Ready Bundles

Generate `GIFT-Eval` (97/97, Phase 116 verified) and `fev-bench` (100/100) submission bundles with:

```bash
python scripts/export_leaderboard_submissions.py \
  --gift-shards-dir /path/to/phase116/p116_shards \
  --fev-merged /path/to/fev100_merged.json \
  --out-dir ./leaderboard_submissions \
  --org tablinum
```

---

## 2. `GIFT-Eval` & `GIFT-Eval-CTX` (`SalesforceAIResearch/gift-eval`)

Leaderboard Space: https://huggingface.co/spaces/Salesforce/GIFT-Eval-CTX  
Repository: https://github.com/SalesforceAIResearch/gift-eval

### Submission Steps
1. Fork `SalesforceAIResearch/gift-eval`.
2. Copy each exported model directory into `results/`:
   - `results/aion-tiny/` (`all_results.csv` + `config.json` **only**)
   - `results/aion-mini/`
   - `results/aion-small/`
   - `results/aion-base/`
   - `results/aion-large/`
3. Verify each `all_results.csv` has **97 rows** (one per `dataset/freq/term` task) and finite `eval_metrics/MASE[0.5]` and `eval_metrics/mean_weighted_sum_quantile_loss`.
4. Ensure `config.json` specifies `model`, `model_type: "zero-shot"`, `license: "apache-2.0"`, and `url: "https://huggingface.co/tablinum/aion-<size>"`.
5. Open a Pull Request against `SalesforceAIResearch/gift-eval` referencing the public Hugging Face repos and reproduction command.
   - **Note on `GIFT-Eval-CTX`:** Confirm whether the CTX leaderboard requires an extended-context flag or separate folder/metadata column in `config.json` before submitting the PR (our causal pipeline already supports full context up to `14,336` steps).

---

## 3. `fev-bench` (`autogluon/fev`)

Leaderboard Space: https://huggingface.co/spaces/autogluon/fev-bench  
Repository: https://github.com/autogluon/fev

### Submission Steps
1. Fork `autogluon/fev`.
2. Add a thin wrapper under `models/` pointing to `aion-forecast` (`AionPipeline.from_pretrained("tablinum/aion-<size>")`).
3. Include the exported per-task summaries (`fev_bench/aion-<size>.csv`, 100 tasks: `MASE`, `SQL`) generated from the final verified merged run (update from Phase 115B to Phase 116 once `fev100_s2..s3` complete).
4. Submit a PR to `autogluon/fev` — once merged, the automated pipeline refreshes the live Hugging Face leaderboard Space.

---

## 4. Hugging Face Native Evaluations (`model-index` & `.eval_results/`)

### `model-index` (Already Enabled on All 5 Model Cards!)
Every `tablinum/aion-{tiny,mini,small,base,large}/README.md` includes a validated `model-index` YAML block in its frontmatter reporting:
- `GIFT-Eval` (97 tasks, Phase 116 verified): `MASE Skill (%)`, `WQL Skill (%)`
- `fev-bench` (100 tasks, Phase 115B verified): `MASE Skill (%)`, `SQL Skill (%)`
- `TIME` (98 tasks, Phase 115B verified): `MASE Skill (%)`, `CRPS Skill (%)`

### Optional `.eval_results/*.yaml` (Decentralized HF Benchmark Leaderboards)
When HF benchmark datasets define an `eval.yaml` task ID, you can also add `.eval_results/gift_eval.yaml` (and `fev_bench.yaml`) to each model repo:

```yaml
- dataset:
    id: Salesforce/GiftEval
    task_id: default
  value: 36.703
  date: "2026-12-23"
  source:
    url: https://github.com/chadstthomas-svg/aion-time-series
    name: Phase 116 Verified 97-Task Evaluation
  user: tablinum
  notes: "MASE skill (%) relative to Seasonal Naive, C3-card anchored, strictly causal"
```

---

## 5. Pre-Submission Checklist
- [ ] All 5 `tablinum/aion-*` HF repos flipped from `private=True` → `private=False` on launch day.
- [ ] Phase 116 `fev-bench` (100/100) and `TIME` (98/98) merged, verified, and SHA-256 checksums added.
- [ ] `aion-forecast` published to PyPI so leaderboard maintainers can reproduce with `pip install aion-forecast`.
- [ ] Pure Apache-2.0 / MIT audit verified (zero proprietary or restrictive weights).


---

## 6. Verified Live Upstream Schema Audit (Dec 24, 2026)

Before opening PRs, both live upstream repos were inspected via `gh api`:

- **`SalesforceAIResearch/gift-eval` (`results/<model>/all_results.csv`):** Requires **15 exact columns**:
  `dataset,model,eval_metrics/MSE[mean],eval_metrics/MSE[0.5],eval_metrics/MAE[0.5],eval_metrics/MASE[0.5],eval_metrics/MAPE[0.5],eval_metrics/sMAPE[0.5],eval_metrics/MSIS,eval_metrics/RMSE[mean],eval_metrics/NRMSE[mean],eval_metrics/ND[0.5],eval_metrics/mean_weighted_sum_quantile_loss,domain,num_variates`
  and `config.json` keys: `model, model_type, model_dtype, model_link, code_link, org, testdata_leakage, replication_code_available`.
  - **SUBMITTED LIVE (`Dec 25, 2026`):** https://github.com/SalesforceAIResearch/gift-eval/pull/307
  - All 5 folders (`results/AION ({Tiny,Mini,Small,Base,Large})/`) contain only `all_results.csv` (97/97 configs, 0 NaNs/Infs, `domain` matched to `chronos_bolt_base`) and `config.json` (`model_type: "pretrained"`, `testdata_leakage: "No"`, `replication_code_available: "Yes"`, `code_link: "https://pypi.org/project/aion-forecast/"`).
  - Official validator `python scripts/validate_results.py`: **5/5 `PASS`**.
  - Verified Phase 117 97/97 `GIFT-Eval` skill scores (vs. `Seasonal_Naive` / `Chronos-3 (*)` CSVs):
    - **`AION (Large)`:** **38.20% MASE** (`+1.92` vs. C3 Large `36.28%`), **58.07% WQL** (`+1.07` vs. C3 Large `57.01%`)
    - `AION (Base)`: `37.48%` MASE (`+1.93`), `57.59%` WQL (`+1.13`)
    - `AION (Small)`: `36.66%` MASE (`+1.80`), `56.99%` WQL (`+1.08`)
    - `AION (Mini)`: `35.49%` MASE (`+1.94`), `56.10%` WQL (`+1.11`)
    - `AION (Tiny)`: `34.59%` MASE (`+2.26`), `55.26%` WQL (`+1.32`)
- **`autogluon/fev` (`benchmarks/fev_bench/results/<model>.csv`):** Requires **34 exact columns** (including `WAPE`, `WQL`, `training_time_s`, `inference_time_s`, `fev_version`, `model_class`, `model_kwargs`, dataset config fields), a thin wrapper under `models/aion/`, and entries in `benchmarks/fev_bench/models.yaml`.
  - **SUBMITTED & UPDATED (`Dec 27, 2026`, commit `0876e61`):** https://github.com/autogluon/fev/pull/276
  - Thin wrapper: `models/aion/model.py` + `models/aion/requirements.txt` (`aion-forecast[fev]==0.1.4`), pinned 40-char HF commit SHAs for all 5 `tablinum/aion-*` repos (`config.json` v1.1 clean zero-overlap pool, `trained_on_datasets = []`, `zero_shot: false`).
  - Family visibility: `aion-large` visible; `aion-{tiny,mini,small,base}` set to `hidden: true` per repo family rule.
  - Verified **official unmodified `models/evaluate.py -m aion`** 100/100 `fev-bench` scores (`pytest test/test_fev_bench_submissions.py`: **384 passed, 13 skipped, 0 failed**; **0 overlapping datasets**):
    - **`AION (Large)`:** **`54.52%` SQL** (`+1.02` vs. C3 Large `53.50%`), **`44.22%` MASE** (`+1.19` vs. `43.03%`), `8.5s` E2E/100 — **#1 on both SQL and MASE!**
    - `AION (Base)`: `54.20%` SQL (`+1.08`), `43.91%` MASE (`+1.27`), `4.6s` E2E/100
    - `AION (Small)`: `53.76%` SQL (`+1.20`), `43.38%` MASE (`+1.44`), `3.6s` E2E/100
    - `AION (Mini)`: `52.13%` SQL (`+0.96`), `41.33%` MASE (`+1.06`), `3.1s` E2E/100
    - `AION (Tiny)`: `51.09%` SQL (`+1.14`), `40.12%` MASE (`+1.28`)
  - Real measured per-task `training_time_s` (validation-fold fitting) and `inference_time_s` (test-window forecasting) recorded on every row (`median ~23s train / 8–23s inf`).
