#!/usr/bin/env python3
"""GPU 3 Standalone Official 295-Task Benchmark for Codex's Independent AION-Phase-106 (24.8M, zero Chronos).

Evaluates AION-Phase-106-Independent.zip using the exact pinned score_task evaluators:
  - TIME:      98 tasks (MASE, CRPS)
  - GIFT-Eval: 97 tasks (MASE, mean_weighted_sum_quantile_loss)
  - fev-bench: 100 tasks (MASE, SQL)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from p115_common import PROTOCOL_FILE, TASKS_FILE, build_aion106_predictor, freq_to_period
from score_task import calendar_period, fev_score, gift_score, time_score

FEV_TASKS_YAML = Path("/bench/vendor/fev/benchmarks/fev_bench/tasks.yaml")


def safe_calendar_period(freq) -> int:
    if not freq:
        return 1
    try:
        return max(1, int(calendar_period(freq)))
    except Exception:
        return max(1, int(freq_to_period(str(freq))))


class Aion106ScoreAdapter:
    """Thin adapter matching score_task.{fev_score,gift_score,time_score} interface."""

    def __init__(self, pred_fn, batch_size: int = 64):
        self.pred_fn = pred_fn
        self.size = "tiny"
        self.batch_size = int(batch_size)
        self.known_covariate_version = 0

    def predict(self, inputs, horizon: int, period: int, known_covariates=None):
        del known_covariates  # Aion106 is univariate, zero Chronos weights/covariate head
        arr2d_list = [np.atleast_2d(np.asarray(x, dtype=np.float32)) for x in inputs]
        return self.pred_fn(arr2d_list, int(horizon), None, max(1, int(period)))


def _save_json(out_path: Path, payload: dict):
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(out_path)


def _metric_summary(rows: dict[str, dict], keys: tuple[str, ...]) -> dict:
    out = {"count": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows.values() if isinstance(r, dict) and r.get(k) is not None and math.isfinite(float(r[k]))]
        if vals:
            pos = [v for v in vals if v > 0]
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_median"] = float(np.median(vals))
            out[f"{k}_geomean"] = float(math.exp(np.mean(np.log(pos)))) if pos else None
        else:
            out[f"{k}_mean"] = None
            out[f"{k}_median"] = None
            out[f"{k}_geomean"] = None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", type=str, default="/scratch/AION-Phase-106-Independent.zip")
    parser.add_argument("--out", type=str, default="/scratch/p115_aion106_295task.json")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--suites", type=str, default="fev-bench,GIFT-Eval,TIME")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== Phase 115 Standalone AION-Phase-106-Independent 295-Task Benchmark ===", flush=True)
    fb_stats: defaultdict = defaultdict(int)
    model, pred_fn = build_aion106_predictor(
        args.zip_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        fb_stats=fb_stats,
        batch_size=args.batch_size,
        extract_dir="/scratch/aion106",
        apply_postproc=False,
    )
    adapter = Aion106ScoreAdapter(pred_fn, batch_size=args.batch_size)
    print(f"Loaded Aion106 on {'cuda' if torch.cuda.is_available() else 'cpu'} in {time.perf_counter() - t0:.1f}s", flush=True)

    registry = json.loads(TASKS_FILE.read_text())
    protocol = json.loads(PROTOCOL_FILE.read_text())
    suites_run = [s.strip() for s in args.suites.split(",") if s.strip()]
    out_path = Path(args.out)

    results = {
        "model": "AION-Phase-106-Independent",
        "params": 24844866,
        "zip_path": args.zip_path,
        "suites": {},
        "summaries": {},
        "errors": {},
        "fallback_stats": {},
    }

    # 1) fev-bench (100 tasks)
    if "fev-bench" in suites_run:
        ts = time.perf_counter()
        fev_keys = sorted(registry["fev-bench"].keys())
        fev_rows, fev_errs = {}, {}
        print(f"\n--- Aion106 fev-bench ({len(fev_keys)} tasks) ---", flush=True)
        for i, key in enumerate(fev_keys, 1):
            ti = time.perf_counter()
            try:
                m = fev_score(adapter, FEV_TASKS_YAML, registry["fev-bench"][key], period=safe_calendar_period)
                m["elapsed_s"] = round(time.perf_counter() - ti, 3)
                fev_rows[key] = m
                print(f"  [FEV {i:3d}/{len(fev_keys)}] {key:<38} MASE={m.get('MASE'):.4f} SQL={m.get('SQL'):.4f} ({m['elapsed_s']:.1f}s)", flush=True)
            except Exception as exc:
                fev_errs[key] = repr(exc)
                print(f"  [FEV {i:3d}/{len(fev_keys)}] {key:<38} ERROR: {exc}", flush=True)
        results["suites"]["fev-bench"] = fev_rows
        results["errors"]["fev-bench"] = fev_errs
        results["summaries"]["fev-bench"] = _metric_summary(fev_rows, ("MASE", "SQL"))
        results["summaries"]["fev-bench"]["elapsed_s"] = round(time.perf_counter() - ts, 1)
        results["fallback_stats"] = dict(fb_stats)
        _save_json(out_path, results)
        print(f"Saved fev-bench checkpoint ({len(fev_rows)}/{len(fev_keys)} ok, {len(fev_errs)} err)", flush=True)

    # 2) GIFT-Eval (97 tasks)
    if "GIFT-Eval" in suites_run:
        ts = time.perf_counter()
        gift_keys = sorted(registry["GIFT-Eval"].keys())
        gift_rows, gift_errs = {}, {}
        print(f"\n--- Aion106 GIFT-Eval ({len(gift_keys)} tasks) ---", flush=True)
        for i, key in enumerate(gift_keys, 1):
            ti = time.perf_counter()
            try:
                m = gift_score(adapter, registry["GIFT-Eval"][key], period=safe_calendar_period)
                # Normalize WQL key name for convenience
                wql_key = next((k for k in m.keys() if "WeightedSumQuantileLoss" in k or "quantile_loss" in k.lower()), None)
                row = {
                    "MASE": float(m["MASE[0.5]"]) if "MASE[0.5]" in m else (float(m["MASE"]) if "MASE" in m else None),
                    "WQL": float(m[wql_key]) if wql_key is not None else None,
                    "raw_metrics": {k: float(v) for k, v in m.items()},
                    "elapsed_s": round(time.perf_counter() - ti, 3),
                }
                gift_rows[key] = row
                print(f"  [GIFT {i:2d}/{len(gift_keys)}] {key:<38} MASE={row['MASE']:.4f} WQL={row['WQL']:.4f} ({row['elapsed_s']:.1f}s)", flush=True)
            except Exception as exc:
                gift_errs[key] = repr(exc)
                print(f"  [GIFT {i:2d}/{len(gift_keys)}] {key:<38} ERROR: {exc}", flush=True)
        results["suites"]["GIFT-Eval"] = gift_rows
        results["errors"]["GIFT-Eval"] = gift_errs
        results["summaries"]["GIFT-Eval"] = _metric_summary(gift_rows, ("MASE", "WQL"))
        results["summaries"]["GIFT-Eval"]["elapsed_s"] = round(time.perf_counter() - ts, 1)
        results["fallback_stats"] = dict(fb_stats)
        _save_json(out_path, results)
        print(f"Saved GIFT-Eval checkpoint ({len(gift_rows)}/{len(gift_keys)} ok, {len(gift_errs)} err)", flush=True)

    # 3) TIME (98 tasks)
    if "TIME" in suites_run:
        ts = time.perf_counter()
        time_keys = sorted(registry["TIME"].keys())
        time_rows, time_errs = {}, {}
        print(f"\n--- Aion106 TIME ({len(time_keys)} tasks) ---", flush=True)
        for i, key in enumerate(time_keys, 1):
            ti = time.perf_counter()
            try:
                m = time_score(adapter, registry["TIME"][key], period=safe_calendar_period)
                m["elapsed_s"] = round(time.perf_counter() - ti, 3)
                time_rows[key] = m
                print(f"  [TIME {i:2d}/{len(time_keys)}] {key:<38} MASE={m.get('MASE'):.4f} CRPS={m.get('CRPS'):.4f} ({m['elapsed_s']:.1f}s)", flush=True)
            except Exception as exc:
                time_errs[key] = repr(exc)
                print(f"  [TIME {i:2d}/{len(time_keys)}] {key:<38} ERROR: {exc}", flush=True)
        results["suites"]["TIME"] = time_rows
        results["errors"]["TIME"] = time_errs
        results["summaries"]["TIME"] = _metric_summary(time_rows, ("MASE", "CRPS"))
        results["summaries"]["TIME"]["elapsed_s"] = round(time.perf_counter() - ts, 1)
        results["fallback_stats"] = dict(fb_stats)
        _save_json(out_path, results)
        print(f"Saved TIME checkpoint ({len(time_rows)}/{len(time_keys)} ok, {len(time_errs)} err)", flush=True)

    results["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    _save_json(out_path, results)
    print(f"=== Fallback stats: {dict(fb_stats)} ===", flush=True)
    print(f"=== Total elapsed: {results['total_elapsed_s']}s ===", flush=True)
    print("P115_AION106_295_DONE", flush=True)


if __name__ == "__main__":
    main()
