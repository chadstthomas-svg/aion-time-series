#!/usr/bin/env python3
"""Merge Phase 116 4-way shards and score all 295 tasks x 5 sizes vs Chronos-3 Card (+5.0% MASE target)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

P116_DIR = Path("/mnt/hdd/aion-2026-12-09-re-2/phase116")
SHARD_DIR = P116_DIR / "p116_shards"
MERGED_DIR = P116_DIR / "p116_merged"
P10B_DIR = Path("/mnt/hdd/aion-2026-12-09-re-2/phase10b/first_origin_v1")

CARDS = {
    "fev-bench": {"large": (43.0, 53.5), "base": (42.6, 53.1), "small": (41.9, 52.6), "mini": (40.3, 51.2), "tiny": (38.8, 49.9)},
    "GIFT-Eval": {"large": (36.3, 56.9), "base": (35.6, 56.4), "small": (34.9, 55.9), "mini": (33.6, 54.9), "tiny": (32.3, 53.8)},
    "TIME":      {"large": (38.5, 48.5), "base": (38.4, 48.4), "small": (37.9, 48.1), "mini": (37.0, 47.2), "tiny": (36.1, 46.3)},
}
P10B_BEST_SKILL = {
    "fev-bench": {"large": 44.425, "base": 44.162, "small": 43.667, "mini": 42.135, "tiny": 41.205},
    "GIFT-Eval": {"large": 37.805, "base": 37.307, "small": 36.224, "mini": 35.084, "tiny": 34.292},
    "TIME":      {"large": 38.486, "base": 38.192, "small": 37.807, "mini": 37.203, "tiny": 36.710},
}


def gm(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x)) and float(x) > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def merge_suite(prefix: str, expected: int, suite_name: str, out_name: str) -> dict | None:
    tasks, fb, found = {}, {}, 0
    for i in range(4):
        p = SHARD_DIR / f"{prefix}_shard{i}.json"
        if not p.exists():
            continue
        found += 1
        d = json.loads(p.read_text())
        tasks.update(d["tasks"])
        for k, v in d.get("fallback_stats", {}).items():
            fb[k] = fb.get(k, 0) + int(v)
    if not tasks:
        print(f"[{suite_name}] No shards present yet.")
        return None
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"suite": suite_name, "count": len(tasks), "expected": expected, "shards": found, "tasks": tasks, "fallback_stats": fb}, indent=2)
    merged = json.loads(raw)
    merged["sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    (MERGED_DIR / out_name).write_text(json.dumps(merged, indent=2) + "\n")
    print(f"[{suite_name}] Merged {len(tasks)}/{expected} tasks from {found}/4 shards -> {out_name} (fb={fb})")
    return merged


def report_suite(merged: dict, p10b_file: str, p10b_ref_var: str, mase_key: str, prob_key: str, variants: list[str]):
    suite, tasks = merged["suite"], merged["tasks"]
    p10b = json.loads((P10B_DIR / p10b_file).read_text())["tasks"]
    keys = sorted(k for k in tasks if k in p10b)
    print(f"\n=== {suite} ({len(keys)} matched tasks) ===")
    for sz in ("tiny", "mini", "small", "base", "large"):
        c_mase, _ = CARDS[suite][sz]
        tgt = c_mase * 1.05
        p10b_m = gm([p10b[k]["metrics"][p10b_ref_var.format(sz=sz)][mase_key] for k in keys])
        sk_anchor = P10B_BEST_SKILL[suite][sz]
        c3_m = gm([tasks[k]["metrics"][f"C3_{sz}"][mase_key] for k in keys])
        c3_p = gm([tasks[k]["metrics"][f"C3_{sz}"][prob_key] for k in keys])
        print(f"  {sz:<6} (C3 card={c_mase:.1f}%, +5%={tgt:.3f}%):")
        for vp in variants:
            vn = vp.format(sz=sz)
            if vn not in tasks[keys[0]]["metrics"]:
                continue
            vm = gm([tasks[k]["metrics"][vn][mase_key] for k in keys])
            vp_v = gm([tasks[k]["metrics"][vn][prob_key] for k in keys])
            sk = 100.0 * (1.0 - (1.0 - sk_anchor / 100.0) * (vm / p10b_m))
            rel = 100.0 * (sk / c_mase - 1.0)
            tag = "PASS" if sk >= tgt else f"{sk - tgt:+.2f} pp"
            print(f"    {vn:<34} skill~={sk:6.3f}% ({rel:+5.2f}% rel) [{tag:<8}] | vs C3: MASE {100*(1-vm/c3_m):+5.2f}%  PROB {100*(1-vp_v/c3_p):+5.2f}%")


def main():
    gift = merge_suite("p116_gift97", 97, "GIFT-Eval", "gift97_merged.json")
    tm = merge_suite("p116_time98", 98, "TIME", "time98_merged.json")
    fev = merge_suite("p116_fev100", 100, "fev-bench", "fev100_merged.json")

    if gift:
        report_suite(gift, "gift97_merged.json", "AION_{sz}_S7_v2", "MASE[0.5]", "mean_weighted_sum_quantile_loss",
                     ["AION_{sz}_S7_online", "AION_{sz}_S7_online_fg", "AION_{sz}_S7_online_fg_subd", "AION_{sz}_S7_online_fg_tight", "AION_{sz}_S7_online_fg_nosub"])
    if tm:
        report_suite(tm, "time98_merged.json", "AION_{sz}_S7_soft", "MASE", "CRPS",
                     ["AION_{sz}_S7_online", "AION_{sz}_S7_online_dof", "AION_{sz}_S7_online_dof_nop1g", "AION_{sz}_S7_online_dof_a106", "AION_{sz}_S7_online_mod_nop1g_a106"])
    if fev:
        report_suite(fev, "fev100_merged.json", "AION_{sz}_S7_nocov", "MASE", "SQL",
                     ["AION_{sz}_S7_subdaily", "AION_{sz}_S7_subdaily_nosub", "AION_{sz}_S7_subdaily_v2_nosub", "AION_{sz}_S7_subdaily_v2_nosub_a106", "AION_{sz}_S7_subdaily_nosub_eb10", "AION_{sz}_S7_all_nosub_eb10"])


if __name__ == "__main__":
    main()
