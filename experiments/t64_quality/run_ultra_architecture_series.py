#!/usr/bin/env python3
"""Durable, sequential, safety-gated local runner for PRIVATE architecture sweep.

Never runs concurrently with another T64-CS trainer and never kills/restarts
an agent or model server. Each arm's launcher verifies current pins, host
memory, create-only run dirs and owner-private admission independently.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.t64_quality.ultra_architecture_sweep import (
    DEFAULT_ROOT, REPO, sha
)

CANARY_AFTER_M1 = [
    "E1_engram_shared", "H1_engram_moe_top1", "M2_moe_top2_shared",
    "M3_moe_top2_routetied", "R6_recur6_shared", "A1_recur3_unshared"
]
MATCHED_PILOTS = [
    "A1_recur3_unshared", "A2_recur3_shared",
    "R5_recur5_shared", "R6_recur6_shared", "E1_engram_shared",
]
MOE_CHOICES = ["M1_moe_top1_shared", "M2_moe_top2_shared", "M3_moe_top2_routetied"]


def select_moe_candidate(root: Path):
    stats = []
    for arm in MOE_CHOICES:
        if not finished_successfully(root, "canary", arm):
            continue
        p = root / ("canary_" + arm) / "progress.json"
        if not p.is_file():
            continue
        row = json.loads(p.read_text())
        drop = row.get("expert_drop_frac")
        balance = row.get("router_balance")
        if isinstance(drop, (float, int)) and isinstance(balance, (float, int)):
            stats.append((float(drop), abs(float(balance) - 1.0), arm))
    if not stats:
        return None, []
    stats.sort()
    return stats[0][2], [dict(arm=x[2], expert_drop_frac=x[0], balance_deviation=x[1]) for x in stats]


def receipt(root: Path, phase: str, arm: str):
    p = root / (phase + "_" + arm) / "training_launch_receipt.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (ValueError, OSError):
        return None


def finished_successfully(root: Path, phase: str, arm: str) -> bool:
    r = receipt(root, phase, arm)
    if not r or r.get("status") != "FINISHED_EXIT_0" or r.get("exit_code") != 0:
        return False
    p = root / (phase + "_" + arm)
    return (p / "final.pt").is_file() and (p / "latest.pt").is_file() and r.get("final.pt_sha256") == sha(p / "final.pt")


def run_sequence(root: Path, output: Path, *, pilots: bool) -> int:
    if output.exists():
        raise RuntimeError("create-only series journal already exists")
    root.mkdir(parents=True, exist_ok=True)
    with output.open("x", buffering=1) as journal:
        def emit(event, **extra):
            item = dict(event=event, epoch=time.time(), **extra)
            journal.write(json.dumps(item, sort_keys=True) + "\n")
            print(json.dumps(item, sort_keys=True), flush=True)
        emit("SERIES_BEGUN", pilot_phase=pilots,
             note="private only; independent validation not yet certified")
        # Prior stages must have completed: neither may be cancelled or killed.
        for arm in ("A2_recur3_shared", "R5_recur5_shared", "M1_moe_top1_shared"):
            emit("WAIT_FOR_PRIOR", arm=arm)
            deadline = time.monotonic() + 240
            while not finished_successfully(root, "canary", arm):
                r = receipt(root, "canary", arm)
                if r and r.get("exit_code") is not None and r["exit_code"] != 0:
                    emit("HALT_PRIOR_FAILED", arm=arm)
                    return 2
                if time.monotonic() > deadline:
                    emit("HALT_PRIOR_INCOMPLETE", arm=arm)
                    return 3
                time.sleep(5)
        for phase in ("canary", "pilot"):
            if phase == "canary":
                arms = CANARY_AFTER_M1
            elif pilots:
                choice, rankings = select_moe_candidate(root)
                emit("MOE_PILOT_SELECTION", chosen=choice, rankings=rankings,
                     caveat="pilot is exploratory; router drops and heldout integrity unresolved")
                arms = MATCHED_PILOTS + ([choice] if choice else [])
            else:
                arms = []
            for arm in arms:
                if finished_successfully(root, phase, arm):
                    emit("EXISTING_VALIDATED", phase=phase, arm=arm)
                    continue
                if (root / (phase + "_" + arm)).exists():
                    emit("HALT_OCCUPIED_INCOMPLETE", phase=phase, arm=arm)
                    return 4
                emit("ARM_LAUNCH", phase=phase, arm=arm)
                argv = [sys.executable, "-u", str(REPO / "experiments/t64_quality/ultra_architecture_sweep.py"),
                        "--phase", phase, "--arm", arm, "--root", str(root), "--execute"]
                res = subprocess.run(argv, cwd=REPO)
                emit("ARM_DONE", phase=phase, arm=arm, exit_code=res.returncode,
                     verified=finished_successfully(root, phase, arm))
                if res.returncode != 0 or not finished_successfully(root, phase, arm):
                    emit("HALT_ARM_FAILED", phase=phase, arm=arm)
                    return res.returncode or 5
        emit("SERIES_COMPLETED", pilots=pilots)
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--journal", type=Path, required=True)
    p.add_argument("--include-pilots", action="store_true")
    a = p.parse_args()
    raise SystemExit(run_sequence(a.root, a.journal, pilots=a.include_pilots))


if __name__ == "__main__":
    main()
