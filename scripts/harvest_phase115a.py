#!/usr/bin/env python3
"""Reattach to existing Phase 115A Kubernetes pods (NEVER recreates running pods) and harvest JSON outputs.

Targets:
  - time30       -> p115a_time30.json       (marker: P115A_TIME30_DONE)
  - gift30       -> p115a_gift30.json       (marker: P115A_GIFT30_DONE)
  - aion106_295  -> p115_aion106_295task.json (marker: P115_AION106_295_DONE)
"""

from __future__ import annotations

import os

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

P115_DIR = Path("/mnt/hdd/aion-2026-12-09-re-2/phase115")
SSH_BASE = [
    "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
    "-i", os.path.expanduser(os.environ.get("AION_SSH_KEY", "~/.ssh/id_ed25519")), os.environ.get("AION_CLUSTER_HOST", "user@cluster-host"),
]

TARGETS = [
    {"name": "time30", "prefix": "tsfm-aion-p115a-time30-aa7b7fd3", "out": "p115a_time30.json", "marker": "P115A_TIME30_DONE"},
    {"name": "gift30", "prefix": "tsfm-aion-p115a-gift30-d8b31c2a", "out": "p115a_gift30.json", "marker": "P115A_GIFT30_DONE"},
    {"name": "aion106_295", "prefix": "tsfm-aion-p115a-aion106-295-3cd54b6e", "out": "p115_aion106_295task.json", "marker": "P115_AION106_295_DONE"},
]


def remote(cmd: str, **kw):
    for attempt in range(5):
        try:
            return subprocess.run(SSH_BASE + [cmd], check=True, **kw)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 255:
                raise
            if attempt < 4:
                time.sleep(3)
                continue
            raise


def query(cmd: str) -> str:
    return remote(cmd, capture_output=True, text=True, timeout=45).stdout.strip()


def harvest_one(cfg: dict, wait_seconds: int = 0) -> dict:
    name, prefix, out_file, marker = cfg["name"], cfg["prefix"], cfg["out"], cfg["marker"]
    local_out = P115_DIR / out_file
    local_log = P115_DIR / f"p115a_{name}.log"

    pods = json.loads(query(f"kubectl get pods -l job-name={prefix} -o json")).get("items", [])
    if not pods:
        return {"name": name, "status": "missing", "detail": f"No pod found for job {prefix}"}
    pod = pods[0]["metadata"]["name"]
    phase = pods[0]["status"].get("phase", "Unknown")
    print(f"[{name}] pod={pod} phase={phase}", flush=True)

    deadline = time.time() + max(0, int(wait_seconds))
    while True:
        try:
            pstat = query(f"kubectl get pod {pod} -o jsonpath='{{.status.phase}} {{.status.containerStatuses[0].state.terminated.exitCode}}'")
        except Exception as exc:
            return {"name": name, "status": "ssh_error", "detail": str(exc)}

        if pstat.startswith("Failed"):
            logs = query(f"kubectl logs {pod} --tail=120")
            (P115_DIR / f"p115a_{name}_fail.log").write_text(logs + "\n")
            return {"name": name, "status": "failed", "phase": pstat, "detail": logs[-400:]}

        if pstat.startswith("Succeeded"):
            logs = query(f"kubectl logs {pod}")
            local_log.write_text(logs + "\n")
            return {"name": name, "status": "exited_succeeded", "phase": pstat, "has_marker": marker in logs, "note": "Pod already exited before .verified; container fs gone."}

        # Pod is Running: check .ready immediately
        ready = query(f"kubectl exec {pod} -- sh -c 'test -e /scratch/.ready && echo 1 || echo 0'")
        if ready == "1":
            logs = query(f"kubectl logs {pod}")
            local_log.write_text(logs + "\n")
            if marker not in logs:
                return {"name": name, "status": "ready_missing_marker", "detail": f"Missing {marker}"}
            data = remote(f"kubectl exec {pod} -- cat /scratch/{out_file}", capture_output=True, timeout=240).stdout
            local_out.write_bytes(data)
            remote(f"kubectl exec {pod} -- touch /scratch/.verified", timeout=30)
            print(f"[{name}] HARVESTED {local_out.name} ({len(data)} bytes)", flush=True)
            return {"name": name, "status": "harvested", "path": str(local_out), "bytes": len(data)}

        # Also pull partial checkpoint if aion106_295 is still running
        if name == "aion106_295":
            has_part = query(f"kubectl exec {pod} -- sh -c 'test -s /scratch/{out_file} && echo 1 || echo 0'")
            if has_part == "1":
                pdata = remote(f"kubectl exec {pod} -- cat /scratch/{out_file}", capture_output=True, timeout=180).stdout
                part_path = P115_DIR / "p115_aion106_295task_partial.json"
                part_path.write_bytes(pdata)

        tail = query(f"kubectl logs {pod} | grep -E '(\\[C3_|\\[GIFT |\\[TIME |\\[FEV |SCORED |DONE)' | tail -n 1")
        print(f"[{name}] running: {tail[:140]}", flush=True)

        if time.time() >= deadline:
            return {"name": name, "status": "running", "pod": pod, "last_line": tail}
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-seconds", type=int, default=0, help="0 = single snapshot & harvest if ready; >0 = monitor up to N seconds")
    args = parser.parse_args()

    P115_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(harvest_one, cfg, args.wait_seconds): cfg["name"] for cfg in TARGETS}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                results.append({"name": futs[fut], "status": "exception", "detail": repr(exc)})
    print("\nHARVEST_SUMMARY:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
