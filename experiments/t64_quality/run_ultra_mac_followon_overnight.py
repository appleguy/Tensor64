#!/usr/bin/env python3
"""Fail-closed sequential private follow-on training after the original sweep.

The existing series owns the MPS GPU until SERIES_COMPLETED. Never interrupt
training, model inference, tape, N64 or unrelated agents. Resume requires
explicit inspection of receipts and will never overwrite an occupied job.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.t64_quality.ultra_architecture_sweep import (
    DEFAULT_AUTH, DEFAULT_QUEUE, PHASES, REPO, job_specs,
    run_arm, sha, verify_admission
)
from experiments.t64_quality.prepare_ultra_architecture_followon import (
    ROOT as FOLLOWON_ROOT, NEW, proposed_jobs, require_original_series_complete
)
from experiments.t64_quality.run_ultra_architecture_series import finished_successfully

ORDER = (
    "F5_elastic6_train3to6",
    "F6_elastic6_inject_train3to6",
    "F1_hybrid_top1_cap15_control",
    "F2_hybrid_top1_cap3",
)
STUDY_STEPS = 12000
JOURNAL = FOLLOWON_ROOT / "mac_night_20261012_series.jsonl"


def study_spec(queue: dict, name: str, root: Path) -> dict:
    base = job_specs(queue, "study", root)[0]
    cfg = dict(base["arch"], **NEW[name])
    p = root / ("study_" + name)
    base.update(name=name, phase="study", arch=cfg, target_dir=str(p),
                status="PREPARED_ONLY", private_only=True)
    args = base["argv"]
    args[args.index("--save-dir") + 1] = str(p)
    args[args.index("--arch") + 1] = json.dumps(cfg, sort_keys=True)
    args[args.index("--steps") + 1] = str(STUDY_STEPS)
    args[args.index("--warmup") + 1] = "1000"
    args[args.index("--val-every") + 1] = "1500"
    args[args.index("--val-seqs") + 1] = "64"
    args[args.index("--ckpt-every") + 1] = str(STUDY_STEPS)
    args[args.index("--persona-samples") + 1] = "1"
    args[args.index("--persona-max-new-tokens") + 1] = "32"
    base["training_tokens"] = STUDY_STEPS * 32 * 256
    base["validation_note"] = "legacy contaminated validation, exploratory only"
    return base


def wait_for_original(journal, *, max_hours: float):
    old = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_v1_20261011/series_20261011_v1.jsonl")
    deadline = time.monotonic() + max_hours * 3600
    while True:
        if old.is_symlink() or not old.is_file():
            raise RuntimeError("original journal not available")
        lines = old.read_text().splitlines()
        event = json.loads(lines[-1])["event"] if lines else None
        if event == "SERIES_COMPLETED":
            require_original_series_complete()
            return
        if event in ("HALT_ARM_FAILED", "HALT_PRIOR_FAILED", "HALT_PRIOR_INCOMPLETE",
                     "HALT_OCCUPIED_INCOMPLETE"):
            raise RuntimeError("original series halted: " + event)
        if time.monotonic() > deadline:
            raise RuntimeError("timed out awaiting original series ownership")
        time.sleep(20)


def run(*, root: Path, journal: Path, max_wait_hours: float):
    if journal.exists() or journal.is_symlink():
        raise RuntimeError("create-only journal exists; refuse duplicate overnight runner")
    if subprocess.check_output(["git", "-C", str(REPO), "branch", "--show-current"],
                               text=True).strip() != "main":
        raise RuntimeError("main-only")
    queue = json.loads(DEFAULT_QUEUE.read_text())
    verify_admission(DEFAULT_QUEUE, DEFAULT_AUTH)
    root.mkdir(parents=True, exist_ok=True)
    with journal.open("x", buffering=1) as f:
        def emit(tag, **fields):
            msg = dict(event=tag, time_epoch=time.time(), **fields)
            f.write(json.dumps(msg, sort_keys=True) + "\n")
            print(msg, flush=True)
        emit("QUEUED_WAITING_FOR_ORIGINAL",
             source_queue_sha256=sha(DEFAULT_QUEUE),
             authorization_sha256=sha(DEFAULT_AUTH),
             git_sha=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                             text=True).strip(),
             order=ORDER)
        try:
            wait_for_original(journal, max_hours=max_wait_hours)
            emit("ORIGINAL_COMPLETED_OWNERSHIP_GRANTED")
            for name in ORDER:
                spec = next(j for j in proposed_jobs(queue, "canary", root) if j["name"] == name)
                if not finished_successfully(root, "canary", name):
                    if Path(spec["target_dir"]).exists():
                        raise RuntimeError("occupied unfinished canary: " + name)
                    verify_admission(DEFAULT_QUEUE, DEFAULT_AUTH)
                    emit("CANARY_LAUNCH", arm=name)
                    code = run_arm(spec, DEFAULT_QUEUE, root)
                    if code != 0 or not finished_successfully(root, "canary", name):
                        raise RuntimeError("canary failed: " + name)
                    emit("CANARY_COMPLETE", arm=name)
                study = study_spec(queue, name, root)
                p = Path(study["target_dir"])
                if p.exists() or p.is_symlink():
                    raise RuntimeError("occupied study directory: " + name)
                verify_admission(DEFAULT_QUEUE, DEFAULT_AUTH)
                emit("STUDY_LAUNCH", arm=name, steps=STUDY_STEPS,
                     target_tokens=study["training_tokens"])
                code = run_arm(study, DEFAULT_QUEUE, root)
                if code != 0:
                    raise RuntimeError("study failed: " + name)
                receipt = json.loads((p / "training_launch_receipt.json").read_text())
                progress = json.loads((p / "progress.json").read_text())
                if (receipt.get("status") != "FINISHED_EXIT_0" or
                    progress.get("step") != STUDY_STEPS or
                    progress.get("tokens_seen") != study["training_tokens"] or
                    progress.get("qat") is not True):
                    raise RuntimeError("study receipt/progress mismatch: " + name)
                emit("STUDY_COMPLETE", arm=name,
                     fineweb_nll_exploratory=progress.get("val_nll_fineweb"),
                     training_tok_s=progress.get("tok_s"),
                     expert_drop_frac=progress.get("expert_drop_frac"))
            emit("MAC_FOLLOWON_SERIES_COMPLETE")
        except BaseException as exc:
            emit("MAC_FOLLOWON_SERIES_HALTED", error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=FOLLOWON_ROOT)
    parser.add_argument("--journal", type=Path, default=JOURNAL)
    parser.add_argument("--max-wait-hours", type=float, default=20)
    args = parser.parse_args()
    run(root=args.root, journal=args.journal, max_wait_hours=args.max_wait_hours)


if __name__ == "__main__":
    main()
