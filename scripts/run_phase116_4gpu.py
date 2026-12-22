#!/usr/bin/env python3
"""Launch Phase 116 (12 shards, max_workers=4) on <gpu-node>:
  1. gift97_s0..s3  (flat/nighttime-zero window guard + tight DOF + nosub -> targets 5/5 GIFT-Eval PASS!)
  2. time98_s0..s3  (GIFT-style tight DOF + drop P1g + AION106 + flat guard!)
  3. fev100_s0..s3  (subdaily + nosub [eliminates M_DENSE_1H -14.84%] + balanced eb10 + AION106!)
"""

from __future__ import annotations

import os

import gzip
import hashlib
import io
import json
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path("/home/chad/Documents/Codex/2026-12-09/re-2/work/time-series-foundation-model")
P116_DIR = Path("/mnt/hdd/aion-2026-12-09-re-2/phase116")
AION106_ZIP = Path("/home/chad/Documents/Codex/2026-12-17/rev/outputs/AION-Phase-106-Independent.zip")
OUT_DIR = P116_DIR / "p116_shards"
SSH_BASE = [
    "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
    "-i", os.path.expanduser(os.environ.get("AION_SSH_KEY", "~/.ssh/id_ed25519")), os.environ.get("AION_CLUSTER_HOST", "user@cluster-host"),
]
IMAGE = "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel"
NODE = "<gpu-node>"
VOLUME = "tsfm-score-copy-fd1dbca8"
FULL_VOLUME = "tsfm-bench-3f5cfef6"

JOBS = (
    [
        {"name": f"gift97_s{i}", "script": "p116_gift97_worker.py", "args": f"--shard-idx {i} --num-shards 4", "out": f"p116_gift97_shard{i}.json", "marker": f"P116_GIFT97_SHARD{i}_DONE"}
        for i in range(4)
    ]
    + [
        {"name": f"time98_s{i}", "script": "p116_time98_worker.py", "args": f"--shard-idx {i} --num-shards 4", "out": f"p116_time98_shard{i}.json", "marker": f"P116_TIME98_SHARD{i}_DONE"}
        for i in range(4)
    ]
    + [
        {"name": f"fev100_s{i}", "script": "p116_fev100_worker.py", "args": f"--shard-idx {i} --num-shards 4", "out": f"p116_fev100_shard{i}.json", "marker": f"P116_FEV100_SHARD{i}_DONE"}
        for i in range(4)
    ]
)


def remote(cmd, **kw):
    for attempt in range(8):
        try:
            return subprocess.run(SSH_BASE + [cmd], check=True, **kw)
        except subprocess.TimeoutExpired:
            if attempt < 7:
                time.sleep(5)
                continue
            raise
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 255 and attempt < 7:
                time.sleep(5)
                continue
            raise


def query(cmd):
    return remote(cmd, capture_output=True, text=True, timeout=45).stdout.strip()


def _reset_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.mtime = 0
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    return ti


def build_stage_tar() -> bytes:
    buf = io.BytesIO()
    repo_files = (
        sorted(REPO.glob("src/tsfm_forecast/*.py"))
        + [
            REPO / "tools/benchmarks/score_attention_publisher.py",
            REPO / "tools/benchmarks/score_attention_native.py",
            REPO / "tools/benchmarks/score_task.py",
            REPO / "configs/chronos3-tasks.json",
            REPO / "configs/chronos3-publisher-protocol.json",
        ]
    )
    p116_files = [
        "p115_common.py",
        "p115_models.py",
        "p116_gift97_worker.py",
        "p116_time98_worker.py",
        "p116_fev100_worker.py",
    ]
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for p in repo_files:
                tar.add(p, arcname=str(p.relative_to(REPO)), filter=_reset_tarinfo)
            for fn in p116_files:
                tar.add(P116_DIR / fn, arcname=fn, filter=_reset_tarinfo)
    return buf.getvalue()


def ensure_remote_zip(zip_sha8: str):
    remote_path = f"~/aion106-{zip_sha8}.zip"
    chk = query(f"if [ -f {remote_path} ]; then sha256sum {remote_path} | cut -c1-8; else echo MISSING; fi")
    if chk == zip_sha8:
        print(f"Jump host already has verified {remote_path}", flush=True)
        return
    subprocess.run([
        "rsync", "-avP", "--timeout=30",
        "-e", f"ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o IPQoS=throughput -c aes128-gcm@openssh.com -i {os.path.expanduser(os.environ.get("AION_SSH_KEY", "~/.ssh/id_ed25519"))}",
        str(AION106_ZIP), f"{os.environ.get("AION_CLUSTER_HOST", "user@cluster-host")}:~/aion106-{zip_sha8}.zip",
    ], check=True, timeout=900)


def run_one_job(cfg: dict, payload_bytes: bytes, zip_sha8: str) -> dict:
    jname, script, sargs, out_file, marker = cfg["name"], cfg["script"], cfg["args"], cfg["out"], cfg["marker"]
    local_out = OUT_DIR / out_file
    if local_out.exists() and local_out.stat().st_size > 1000:
        return {"name": jname, "ok": True, "path": str(local_out), "skipped": True}

    cmd_script = f"""set -euo pipefail
cd /scratch
export HOME=/scratch TMPDIR=/scratch PIP_CACHE_DIR=/scratch/pipcache CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export CHRONOS3_FUSED=0
export PYTHONPATH="/scratch/pkgs:/scratch/repos/granite-tsfm-main:/scratch/repos/timesfm-master/src:$PWD:$PWD/src:$PWD/tools/benchmarks:/bench/vendor/fev/src:/bench/vendor/gift/src:/bench/vendor/time/src"
export FEV_DATASETS_PREFIX=/bench/assets/fev-mirror GIFT_EVAL=/bench/assets/GIFT-Eval TIME_DATASET=/bench/assets/TIME HF_HOME=/scratch/hf HF_DATASETS_CACHE=/scratch/datasets
export TOKENIZERS_PARALLELISM=false HF_DATASETS_DISABLE_PROGRESS_BARS=1
mkdir -p "$HF_DATASETS_CACHE" /scratch/pkgs /scratch/hf /scratch/pipcache /scratch/repos
for i in {{1..600}}; do [ -e .go ] && break; sleep 1; done
test -e .go
test -s /scratch/AION-Phase-106-Independent.zip
PIP_BIN=$(command -v /bench/env/bin/pip || command -v pip || command -v /opt/conda/bin/pip)
$PIP_BIN install -q --target /scratch/pkgs --no-deps tirex-2 tfc-t0 rotary-embedding-torch toto-2 dd-unit-scaling unit-scaling docstring-parser jaxtyping wadler-lindig typeguard lightning pytorch-lightning lightning-utilities torchmetrics deprecated scikit-learn joblib threadpoolctl einops cloudpickle wrapt narwhals
if [ ! -d /scratch/repos/timesfm-master/src ]; then
  /bench/env/bin/python -c "import io, tarfile, urllib.request; data = urllib.request.urlopen('https://github.com/google-research/timesfm/archive/refs/heads/master.tar.gz', timeout=120).read(); tarfile.open(fileobj=io.BytesIO(data), mode='r:gz').extractall('/scratch/repos')"
fi
if [ ! -d /scratch/repos/granite-tsfm-main/tsfm_public ]; then
  /bench/env/bin/python -c "import io, tarfile, urllib.request; data = urllib.request.urlopen('https://github.com/ibm-granite/granite-tsfm/archive/refs/heads/main.tar.gz', timeout=120).read(); tarfile.open(fileobj=io.BytesIO(data), mode='r:gz').extractall('/scratch/repos')"
fi
/bench/env/bin/python -u {script} {sargs}
touch .ready
for i in {{1..1800}}; do [ -e .verified ] && break; sleep 1; done
test -e .verified
"""

    digest = hashlib.sha256(payload_bytes + cmd_script.encode() + zip_sha8.encode()).hexdigest()[:8]
    tag = f"aion-p116-{jname.replace('_', '-')}-{digest}"
    kjob = f"tsfm-{tag}"
    print(f"[{jname}] Job={kjob} on {NODE}", flush=True)

    if not query(f"kubectl get job {kjob} --ignore-not-found -o name"):
        pod_spec = {
            "nodeSelector": {"kubernetes.io/hostname": NODE},
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "volumes": [
                {"name": "bench", "persistentVolumeClaim": {"claimName": VOLUME, "readOnly": True}},
                {"name": "benchfull", "persistentVolumeClaim": {"claimName": FULL_VOLUME, "readOnly": True}},
                {"name": "scratch", "emptyDir": {"sizeLimit": "48Gi"}},
            ],
            "containers": [{
                "name": "work",
                "image": IMAGE,
                "imagePullPolicy": "IfNotPresent",
                "command": ["bash", "-c", cmd_script],
                "volumeMounts": [
                    {"name": "bench", "mountPath": "/bench", "readOnly": True},
                    {"name": "benchfull", "mountPath": "/bench_full", "readOnly": True},
                    {"name": "scratch", "mountPath": "/scratch"},
                ],
                "resources": {
                    "requests": {"cpu": "4", "memory": "14Gi", "nvidia.com/gpu": "1", "ephemeral-storage": "48Gi"},
                    "limits": {"cpu": "8", "memory": "36Gi", "nvidia.com/gpu": "1", "ephemeral-storage": "48Gi"},
                },
            }],
        }
        job_spec = {
            "apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": kjob, "labels": {"project": "tsfm", "study": tag}},
            "spec": {"activeDeadlineSeconds": 54000, "ttlSecondsAfterFinished": 3600, "backoffLimit": 0, "template": {"spec": pod_spec}},
        }
        remote("kubectl create -f -", input=json.dumps(job_spec).encode(), timeout=45)

    pod = None
    for i in range(10800):
        pods = json.loads(query(f"kubectl get pods -l job-name={kjob} -o json"))["items"]
        if pods and pods[0]["status"]["phase"] not in ("Pending", "Unknown"):
            pod = pods[0]["metadata"]["name"]
            break
        if i % 24 == 0:
            pstat = pods[0]["status"]["phase"] if pods else "Creating"
            print(f"[{jname} queue {i*5}s] pod={pstat}", flush=True)
        time.sleep(5)
    if not pod:
        return {"name": jname, "ok": False, "error": "Pod did not start"}

    ex = f"kubectl exec {pod} -- "
    if query(ex + "sh -c 'test -e /scratch/.go && echo 1 || echo 0'") == "0":
        remote(f"kubectl exec -i {pod} -- sh -c 'cat > /scratch/AION-Phase-106-Independent.zip' < ~/aion106-{zip_sha8}.zip", timeout=180)
        remote(f"kubectl exec -i {pod} -- sh -c 'cd /scratch && tar xzf - && touch .go'", input=payload_bytes, timeout=240)
        print(f"[{jname}] Staged LAN zip + payload", flush=True)

    consec_errs = 0
    for i in range(14400):
        try:
            phase = query(f"kubectl get pod {pod} -o jsonpath='{{.status.phase}} {{.status.containerStatuses[0].state.terminated.exitCode}}'")
            consec_errs = 0
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            consec_errs += 1
            if consec_errs >= 60:
                return {"name": jname, "ok": False, "error": str(exc)}
            time.sleep(10)
            continue

        if phase == "Succeeded 0":
            break
        if phase.startswith("Failed"):
            logs = query(f"kubectl logs {pod} --tail=120")
            (OUT_DIR / f"p116_{jname}_fail.log").write_text(logs + "\n")
            return {"name": jname, "ok": False, "error": f"Pod failed:\n{logs[-500:]}"}

        try:
            ready = query(ex + "sh -c 'test -e /scratch/.ready && echo 1 || echo 0'")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            time.sleep(5)
            continue

        if ready == "1":
            logs = query(f"kubectl logs {pod}")
            (OUT_DIR / f"p116_{jname}.log").write_text(logs + "\n")
            if marker not in logs:
                return {"name": jname, "ok": False, "error": f"Missing marker {marker}"}
            res_bytes = remote(f"kubectl exec {pod} -- cat /scratch/{out_file}", capture_output=True, timeout=240).stdout
            local_out.write_bytes(res_bytes)
            remote(ex + "touch /scratch/.verified", timeout=30)
            print(f"[{jname}] Retrieved {local_out.name}: {len(res_bytes)} bytes", flush=True)
            return {"name": jname, "ok": True, "path": str(local_out)}

        if i % 24 == 0:
            try:
                tail = query(f"kubectl logs {pod} | grep -E '(\\[C3_|SCORED |DONE)' | tail -n 1")
                print(f"[{jname} {i*5}s] {tail[:120]}", flush=True)
            except Exception:
                pass
        time.sleep(5)

    return {"name": jname, "ok": False, "error": "Timed out"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with AION106_ZIP.open("rb") as f:
        zip_sha8 = hashlib.file_digest(f, "sha256").hexdigest()[:8]
    ensure_remote_zip(zip_sha8)
    payload = build_stage_tar()
    print(f"Phase 116 launcher ready: 12 shards (max_workers=4), code={len(payload)/1e3:.1f} KB, zip_sha={zip_sha8}", flush=True)

    pool = ThreadPoolExecutor(max_workers=4)
    futs = {pool.submit(run_one_job, cfg, payload, zip_sha8): cfg["name"] for cfg in JOBS}
    summaries = []
    for fut in as_completed(futs):
        jname = futs[fut]
        try:
            res = fut.result()
        except Exception as exc:
            res = {"name": jname, "ok": False, "error": repr(exc)}
        summaries.append(res)
        print(f"JOB_COMPLETE {res['name']}: ok={res['ok']}", flush=True)
    pool.shutdown(wait=True)
    print("\nPHASE116_FINISHED:", json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
