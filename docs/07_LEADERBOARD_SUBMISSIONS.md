# Leaderboard Submission Guide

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
