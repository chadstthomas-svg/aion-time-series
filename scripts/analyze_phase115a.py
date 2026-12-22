#!/usr/bin/env python3
"""Unified analysis of all available Phase 115A JSON outputs + standalone Aion106 comparison vs Chronos-3 Tiny."""

from __future__ import annotations

import json
import math
from pathlib import Path

P115_DIR = Path("/mnt/hdd/aion-2026-12-09-re-2/phase115")
P10B_DIR = Path("/mnt/hdd/aion-2026-12-09-re-2/phase10b/first_origin_v1")
SIZES = ["large", "base", "small", "mini", "tiny"]


def gm(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x)) and float(x) > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def summarize_diagnostic(path: Path, suite_label: str, mase_key: str, prob_key: str, variants: list[str]):
    if not path.exists():
        print(f"\n[{suite_label}] NOT YET PRESENT: {path.name}")
        return
    d = json.loads(path.read_text())
    tasks = d["tasks"]
    print(f"\n=== {suite_label} ({len(tasks)} tasks) | fb={d.get('fallback_stats', {})} ===")
    for sz in SIZES:
        c3_m = gm([t["metrics"][f"C3_{sz}"][mase_key] for t in tasks.values()])
        c3_p = gm([t["metrics"][f"C3_{sz}"][prob_key] for t in tasks.values()])
        print(f"  {sz:<6} (C3 {mase_key}={c3_m:.5f}, {prob_key}={c3_p:.5f}):")
        for vp in variants:
            vn = vp.format(sz=sz)
            if vn not in next(iter(tasks.values()))["metrics"]:
                continue
            vm = gm([t["metrics"][vn][mase_key] for t in tasks.values()])
            vp_val = gm([t["metrics"][vn][prob_key] for t in tasks.values()])
            print(f"    {vn:<34} {mase_key}={vm:.5f} ({100*(1-vm/c3_m):+6.2f}%)  {prob_key}={vp_val:.5f} ({100*(1-vp_val/c3_p):+6.2f}%)")


def summarize_aion106():
    full_path = P115_DIR / "p115_aion106_295task.json"
    part_path = P115_DIR / "p115_aion106_295task_partial.json"
    fev_part = P115_DIR / "p115_aion106_fev_partial.json"
    src = full_path if full_path.exists() else (part_path if part_path.exists() else (fev_part if fev_part.exists() else None))
    if src is None:
        print("\n[AION106 standalone] NOT YET PRESENT")
        return
    a = json.loads(src.read_text())
    print(f"\n=== AION-Phase-106-Independent (24.8M, zero Chronos) from {src.name} ===")
    specs = [
        ("fev-bench", "fev100_merged.json", "MASE", "SQL", "MASE", "SQL"),
        ("GIFT-Eval", "gift97_merged.json", "MASE", "WQL", "MASE[0.5]", "mean_weighted_sum_quantile_loss"),
        ("TIME", "time98_merged.json", "MASE", "CRPS", "MASE", "CRPS"),
    ]
    for suite, p10b_fn, am_k, ap_k, bm_k, bp_k in specs:
        rows = a.get("suites", {}).get(suite, {})
        if not rows:
            print(f"  {suite:<10}: 0 tasks scored")
            continue
        p10b = json.loads((P10B_DIR / p10b_fn).read_text())["tasks"]
        keys = sorted(k for k in rows.keys() if k in p10b)
        am = gm([rows[k][am_k] for k in keys])
        ap = gm([rows[k][ap_k] for k in keys])
        bm = gm([p10b[k]["metrics"]["C3_tiny"][bm_k] for k in keys])
        bp = gm([p10b[k]["metrics"]["C3_tiny"].get(bp_k) for k in keys])
        wins = sum(1 for k in keys if rows[k].get(am_k) is not None and rows[k][am_k] < p10b[k]["metrics"]["C3_tiny"][bm_k])
        n_err = len(a.get("errors", {}).get(suite, {}))
        print(f"  {suite:<10} ({len(keys)} matched, {n_err} errs): {am_k}={am:.5f} vs C3-Ti {bm:.5f} ({100*(1-am/bm):+6.2f}%) | {ap_k}={ap:.5f} vs {bp:.5f} ({100*(1-ap/bp):+6.2f}%) | wins={wins}/{len(keys)}")


def main():
    summarize_diagnostic(
        P115_DIR / "p115a_fev30.json", "FEV-30", "MASE", "SQL",
        ["AION_{sz}_S7_nocov_p10b", "AION_{sz}_S7_subdaily", "AION_{sz}_S7_multictx", "AION_{sz}_S7_subdaily_mctx_a106"],
    )
    summarize_diagnostic(
        P115_DIR / "p115a_time30.json", "TIME-30", "MASE", "CRPS",
        ["AION_{sz}_S7_soft_p10b", "AION_{sz}_S7_online", "AION_{sz}_S7_multictx", "AION_{sz}_S7_online_mctx_a106"],
    )
    summarize_diagnostic(
        P115_DIR / "p115a_gift30.json", "GIFT-30", "MASE[0.5]", "mean_weighted_sum_quantile_loss",
        ["AION_{sz}_S7_v2_p10b", "AION_{sz}_S7_online", "AION_{sz}_S7_multictx", "AION_{sz}_S7_online_mctx_a106"],
    )
    summarize_aion106()


if __name__ == "__main__":
    main()
