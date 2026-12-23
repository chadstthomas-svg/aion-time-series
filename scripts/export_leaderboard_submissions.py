#!/usr/bin/env python3
"""Export PR-ready leaderboard submission bundles for GIFT-Eval / GIFT-Eval-CTX and fev-bench.

GIFT-Eval (`SalesforceAIResearch/gift-eval`) expects per model:
  results/<model_name>/all_results.csv
  results/<model_name>/config.json

fev-bench (`autogluon/fev`) expects per-model task CSV summaries suitable for PR submission.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

SIZES = ("tiny", "mini", "small", "base", "large")

# Best single unified strategy per size verified on Phase 116 GIFT-Eval (97/97, fb={})
DEFAULT_GIFT_STRAT = {
    "tiny": "S7_online_fg",
    "mini": "S7_online_fg_tight",
    "small": "S7_online_fg",
    "base": "S7_online_fg",
    "large": "S7_online_fg_tight",
}

DEFAULT_FEV_STRAT = {
    "tiny": "S7_subdaily_a106",
    "mini": "S7_subdaily",
    "small": "S7_subdaily",
    "base": "S7_subdaily",
    "large": "S7_subdaily_v2",
}


def load_gift_tasks(shards_dir: Path) -> dict[str, Any]:
    tasks: dict[str, Any] = {}
    for i in range(4):
        p = shards_dir / f"p116_gift97_shard{i}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing GIFT-Eval shard: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        tasks.update(data.get("tasks", {}))
    if len(tasks) != 97:
        raise ValueError(f"Expected 97 GIFT-Eval tasks, got {len(tasks)}")
    return tasks


def export_gift_eval(shards_dir: Path, out_dir: Path, org: str = "tablinum") -> list[Path]:
    tasks = load_gift_tasks(shards_dir)
    written: list[Path] = []
    for sz in SIZES:
        strat = DEFAULT_GIFT_STRAT[sz]
        model_name = f"aion-{sz}"
        mdir = out_dir / "gift_eval" / "results" / model_name
        mdir.mkdir(parents=True, exist_ok=True)

        csv_path = mdir / "all_results.csv"
        key_name = f"AION_{sz}_{strat}"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "dataset",
                "model",
                "eval_metrics/MASE[0.5]",
                "eval_metrics/mean_weighted_sum_quantile_loss",
            ])
            for task_id in sorted(tasks.keys()):
                metrics = tasks[task_id]["metrics"][key_name]
                writer.writerow([
                    task_id,
                    model_name,
                    f"{float(metrics['MASE[0.5]']):.8f}",
                    f"{float(metrics['mean_weighted_sum_quantile_loss']):.8f}",
                ])

        cfg = {
            "model": model_name,
            "model_type": "zero-shot",
            "model_dtype": "bfloat16",
            "strategy": strat,
            "license": "apache-2.0",
            "org": org,
            "url": f"https://huggingface.co/{org}/{model_name}",
            "github_url": "https://github.com/chadstthomas-svg/aion-time-series",
            "benchmark": "GIFT-Eval",
            "num_tasks": 97,
            "causal_validation": "first_origin_v1 + online expanding windows (min_target_std=1e-6)",
            "notes": "Pure Apache-2.0 / MIT only. Zero proprietary or restrictive weights.",
        }
        cfg_path = mdir / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        written.extend([csv_path, cfg_path])
        print(f"EXPORTED GIFT-Eval: {mdir} (97 rows, strat={strat})")
    return written


def export_fev_bench(fev_merged_path: Path, out_dir: Path, org: str = "tablinum") -> list[Path]:
    if not fev_merged_path.is_file():
        print(f"SKIP fev-bench export (not found): {fev_merged_path}")
        return []
    data = json.loads(fev_merged_path.read_text(encoding="utf-8"))
    tasks = data.get("tasks", {})
    if not tasks:
        print(f"SKIP fev-bench export (empty tasks): {fev_merged_path}")
        return []

    fdir = out_dir / "fev_bench"
    fdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sz in SIZES:
        strat = DEFAULT_FEV_STRAT[sz]
        model_name = f"aion-{sz}"
        key_name = f"AION_{sz}_{strat}"
        sample = next(iter(tasks.values()))["metrics"]
        if key_name not in sample:
            print(f"SKIP fev-bench {model_name}: key {key_name} missing in {fev_merged_path.name}")
            continue
        csv_path = fdir / f"{model_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "model", "strategy", "MASE", "SQL"])
            for task_id in sorted(tasks.keys()):
                metrics = tasks[task_id]["metrics"][key_name]
                writer.writerow([
                    task_id,
                    model_name,
                    strat,
                    f"{float(metrics['MASE']):.8f}",
                    f"{float(metrics['SQL']):.8f}",
                ])
        meta_path = fdir / f"{model_name}.config.json"
        meta_path.write_text(
            json.dumps(
                {
                    "model": model_name,
                    "strategy": strat,
                    "license": "apache-2.0",
                    "org": org,
                    "url": f"https://huggingface.co/{org}/{model_name}",
                    "num_tasks": len(tasks),
                    "source": fev_merged_path.name,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        written.extend([csv_path, meta_path])
        print(f"EXPORTED fev-bench: {csv_path} ({len(tasks)} rows, strat={strat})")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Export GIFT-Eval and fev-bench leaderboard PR bundles.")
    parser.add_argument(
        "--gift-shards-dir",
        type=Path,
        default=Path("/mnt/hdd/aion-2026-12-09-re-2/phase116/p116_shards"),
    )
    parser.add_argument(
        "--fev-merged",
        type=Path,
        default=Path("/mnt/hdd/aion-2026-12-09-re-2/phase115/p115b_merged/fev100_merged.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/hdd/aion-2026-12-09-re-2/release_draft/leaderboard_submissions"),
    )
    parser.add_argument("--org", default="tablinum")
    args = parser.parse_args()

    export_gift_eval(args.gift_shards_dir, args.out_dir, org=args.org)
    export_fev_bench(args.fev_merged, args.out_dir, org=args.org)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
