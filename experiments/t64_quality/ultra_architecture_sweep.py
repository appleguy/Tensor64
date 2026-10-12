#!/usr/bin/env python3
"""Owner-authorized PRIVATE Tensor64 architecture experiments: create-only runs.

This launcher does not auto-schedule or terminate any other process. Run one arm
at a time and verify host contention before starting another. Checkpoints are
private, historical source bytes and original baselines are immutable.
"""
from __future__ import annotations
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
DEFAULT_QUEUE = REPO / "docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json"
DEFAULT_AUTH = REPO / "docs/research_notes/2026-10-11_owner_private_training_authorization_v1.json"
DEFAULT_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_v1_20261011")
BASE_CFG = {
    "d_model": 512, "n_heads": 8, "n_kv_heads": 2, "head_dim": 64,
    "n_physical_layers": 4, "loops": 3, "shared_ffn_hidden": 1408,
    "use_moe": False, "use_engram": False, "core_resident": True,
    "kv_share_loops": False,
}
ARMS = {
    "A1_recur3_unshared": {},
    "A2_recur3_shared": {"kv_share_loops": True},
    "R5_recur5_shared": {"loops": 5, "kv_share_loops": True},
    "R6_recur6_shared": {"loops": 6, "kv_share_loops": True},
    "E1_engram_shared": {"kv_share_loops": True, "use_engram": True},
    "M1_moe_top1_shared": {"kv_share_loops": True, "use_moe": True, "top_k": 1},
    "M2_moe_top2_shared": {"kv_share_loops": True, "use_moe": True, "top_k": 2},
    "M3_moe_top2_routetied": {"kv_share_loops": True, "use_moe": True,
                              "top_k": 2, "route_mode": "per_layer"},
    "H1_engram_moe_top1": {"kv_share_loops": True, "use_engram": True, "use_moe": True,
                          "top_k": 1, "route_mode": "per_layer"},
}
PHASES = {
    "canary": dict(steps=48, batch=8, seq=256, warmup=10, val_every=48, val_seqs=8,
                   ckpt_every=48, log_every=8, persona_samples=1, persona_max_new_tokens=16),
    "pilot": dict(steps=1000, batch=32, seq=256, warmup=100, val_every=250,
                  val_seqs=48, ckpt_every=500, log_every=50, persona_samples=1, persona_max_new_tokens=48),
    "study": dict(steps=10000, batch=32, seq=256, warmup=1000, val_every=1000,
                  val_seqs=128, ckpt_every=2500, log_every=100, persona_samples=2, persona_max_new_tokens=96),
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def job_specs(queue: dict, phase: str, root: Path) -> list[dict]:
    q = queue["jobs"][0]
    a = q["trainer_argv"]
    def arg(k):
        return a[a.index(k) + 1]
    cfgs = PHASES[phase]
    args_base = [
        "--data-dir", arg("--data-dir"), "--mix", arg("--mix"),
        "--seed", arg("--seed"), "--lr", arg("--lr"),
        "--min-lr-frac", arg("--min-lr-frac"), "--weight-decay", arg("--weight-decay"),
        "--engram-lr-mult", arg("--engram-lr-mult"), "--aux-coef", arg("--aux-coef"),
        "--qat-start-frac", arg("--qat-start-frac"), "--persona-pairs", arg("--persona-pairs"),
        "--steps", str(cfgs["steps"]), "--batch-size", str(cfgs["batch"]),
        "--seq-len", str(cfgs["seq"]), "--grad-accum", "1",
        "--warmup", str(cfgs["warmup"]), "--val-every", str(cfgs["val_every"]),
        "--val-seqs", str(cfgs["val_seqs"]), "--ckpt-every", str(cfgs["ckpt_every"]),
        "--log-every", str(cfgs["log_every"]), "--persona-samples", str(cfgs["persona_samples"]),
        "--persona-max-new-tokens", str(cfgs["persona_max_new_tokens"]),
        "--device", "mps", "--no-resume",
    ]
    out = []
    for name, override in ARMS.items():
        cfg = dict(BASE_CFG, **override)
        dest = root / (phase + "_" + name)
        argv = ["/opt/anaconda3/bin/python3", "-u", "experiments/t64_quality/train_t64cs.py",
                "--save-dir", str(dest), "--arch", json.dumps(cfg, sort_keys=True), *args_base]
        out.append({
            "name": name, "phase": phase, "target_dir": str(dest),
            "arch": cfg, "argv": argv,
            "training_tokens": cfgs["steps"] * cfgs["batch"] * cfgs["seq"],
            "status": "PREPARED_ONLY", "validation_note": (
                "Legacy TinyStories and instruct validation are contaminated; "
                "FineWeb independently source-disjoint not proven; scores exploratory only"),
            "model_release_authorized": False,
        })
    return out


def verify_admission(queue: Path, auth: Path):
    from experiments.t64_quality.audit_private_research_training import authorize
    report = authorize(queue, auth, runtime_probe=True)
    if not report["research_data_admitted"]:
        raise RuntimeError("owner-private research admission failed: " + repr(report["errors"]))
    return report


def memory_free_percent() -> int:
    p = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=15)
    if p.returncode:
        raise RuntimeError("memory pressure probe failed")
    import re
    m = re.search(r"System-wide memory free percentage:\s*(\d+)%", p.stdout)
    if m is None:
        raise RuntimeError("memory probe unparseable")
    return int(m.group(1))


def running_training() -> list[str]:
    result = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True,
                            timeout=15, check=True)
    out = []
    for line in result.stdout.splitlines():
        if "python" in line.lower() and "experiments/t64_quality/train_t64cs.py" in line:
            try:
                pid = int(line.strip().split(maxsplit=1)[0])
            except (ValueError, IndexError):
                continue
            if pid != os.getpid():
                out.append(str(pid))
    return out


def run_arm(job: dict, queue_path: Path, root: Path):
    # A mount/device check is mandatory: do not accidentally write private data
    # into repo, Dropbox, or a fallback path if the NVM volume disappears.
    if not Path("/Volumes/NVM/Tensor64-Private/working/t64q1").is_dir():
        raise RuntimeError("private NVM training volume unavailable")
    dest = Path(job["target_dir"])
    if dest.exists() or dest.is_symlink():
        raise RuntimeError("create-only output path already exists: " + str(dest))
    if memory_free_percent() < 35:
        raise RuntimeError("Mac Pro free memory below 35%; do not compete with inference")
    if running_training():
        raise RuntimeError("T64-CS training process already active; do not compete")
    q = json.loads(queue_path.read_text())
    base = Path(job["target_dir"]).parents[2]  # sweep directory, NOT source
    source_dir = Path(q["jobs"][0]["target_dir"]).parent / q["reference_baseline"]
    source = source_dir / "train_persona.bin"
    expected = q["reference_persona_bin"]["sha256"]
    if sha(source) != expected:
        raise RuntimeError("persona input digest mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    frozen_copy = dest / "train_persona.bin"
    with source.open("rb") as s, frozen_copy.open("xb") as d:
        shutil.copyfileobj(s, d, length=4 * 1024 * 1024)
    if sha(frozen_copy) != expected:
        raise RuntimeError("copy of frozen persona tokens failed verification")
    receipt = {
        "schema": "t64-private-architecture-run-v1",
        "job": job, "source_queue_sha256": sha(queue_path),
        "frozen_persona_sha256": expected,
        "repo_git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                                text=True).strip(),
        "created_epoch": time.time(), "status": "STARTING",
        "launch_host": "Mac Pro M2 Ultra", "private_only": True,
    }
    rfile = dest / "training_launch_receipt.json"
    with rfile.open("x") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "6"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    env["PYTHONPATH"] = str(REPO)
    log_path = dest / "training.log"
    os.nice(10)
    print("EXECUTING", job["name"], job["phase"], "at", dest, flush=True)
    with log_path.open("x") as log:
        completed = subprocess.run(job["argv"], cwd=REPO, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
    receipt["status"] = "FINISHED_EXIT_" + str(completed.returncode)
    receipt["exit_code"] = completed.returncode
    receipt["ended_epoch"] = time.time()
    receipt["last_progress"] = (
        json.loads((dest / "progress.json").read_text()) if (dest / "progress.json").is_file() else None)
    for filename in ("final.pt", "latest.pt"):
        p = dest / filename
        if p.is_file():
            receipt[filename + "_sha256"] = sha(p)
    tmp = dest / "training_launch_receipt.next.json"
    with tmp.open("x") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    os.replace(tmp, rfile)
    print("RESULT", receipt["status"], job["name"], flush=True)
    return completed.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--authorization", type=Path, default=DEFAULT_AUTH)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--phase", choices=PHASES, required=True)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--execute", action="store_true", help="Actually train exactly one arm")
    args = ap.parse_args()
    jobs = job_specs(json.loads(args.queue.read_text()), args.phase, args.root)
    if args.manifest:
        if args.manifest.exists():
            raise SystemExit("create-only manifest already exists")
        payload = {
            "schema": "t64-private-arch-sweep-v1", "private_owner_authorization": True,
            "queue_sha256": sha(args.queue), "authorization_sha256": sha(args.authorization),
            "base_git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                                    text=True).strip(),
            "phase": args.phase, "jobs": jobs, "execution": "PREPARED",
        }
        with args.manifest.open("x") as f:
            json.dump(payload, f, indent=2, sort_keys=True); f.write("\n")
        print("PREPARED", len(jobs), args.phase, "arms")
    if not args.execute:
        return
    if not args.arm:
        raise SystemExit("--execute requires exactly one --arm")
    verify_admission(args.queue, args.authorization)
    chosen = next(j for j in jobs if j["name"] == args.arm)
    result = run_arm(chosen, args.queue, args.root)
    raise SystemExit(result)


if __name__ == "__main__":
    main()
