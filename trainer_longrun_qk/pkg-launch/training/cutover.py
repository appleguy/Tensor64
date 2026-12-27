"""Parameterised cooldown cutover planner/runner.

Default mode is a read-only dry run. It takes the live job id and boundary as
arguments (no hardcoded job 245/look 65536), requires the boundary checkpoint
and receipt, prepares a new arm whose resolved.json carries the lineage block
and pinned splice digests, hard-links the parent checkpoint into the new run
root, and emits the next stage plan starting at update boundary+1 with LR
checks through the Megatron-Core schedule adapter.

World-2 branch disabled (M6): this cutover always launches world 1; the stale
slurm-main-w2.sh fallback is not referenced.

--apply performs scancel/wait, new arm creation and parent hard-link.
--run needs its own Slurm GPU allocation and checks the child interpreter
and Megatron environment before the original job can be cancelled.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import schedule as schedule_module
from .trace import bind as bind_trace
from .identity import atomic_json, check_arm, run_id_of, sha256_bytes, sha256_file
from .lineage import (DEFAULT_SCHEDULE_TAIL, load_overlay, validate_lineage,
                      validate_splice_spec)

WORLD = 1
MODE = "lineage-world1"


def _check_boundary(work_root: Path, boundary: int):
    stage = Path(work_root) / "run" / f"train{boundary}"
    ckpt = stage / "checkpoints" / f"step-{boundary:08d}.ckpt"
    receipt_path = stage / "receipt.json"
    if not ckpt.is_file() or ckpt.is_symlink():
        raise FileNotFoundError(f"boundary checkpoint missing or linked: {ckpt}")
    if not receipt_path.is_file():
        raise FileNotFoundError(f"boundary receipt missing: {receipt_path}")
    receipt = json.loads(receipt_path.read_text())
    if int(receipt.get("step", -1)) != boundary:
        raise ValueError("boundary receipt step differs from --boundary")
    return stage, ckpt, receipt


def _schedule_checks(lineage: dict, resolved: dict) -> dict:
    o = resolved["optimizer"]
    spec = dict(kind=o["schedule"], lr=o["lr"], start_step=o["start_step"],
                updates=resolved["updates"], warmup=o["warmup"])
    if "lr_final" in o:
        spec["lr_final"] = o["lr_final"]
    schedule = schedule_module.normalize(spec, schedule_tail=lineage.get("schedule_tail"))
    updates = resolved["updates"]
    boundary = lineage["parent_step"]
    tail = schedule["schedule_tail"]
    probe = [boundary + 1, min(boundary + 2, updates), tail["decay_start"],
             min(tail["decay_start"] + 1, updates), updates - 1, updates]
    probe = sorted(set(s for s in probe if 1 <= s <= updates))
    checks = {"steps": probe,
              "scheduler_args": schedule["scheduler_args"],
              "schedule_tail": tail,
              "lr_sequence_verified": False}
    try:
        schedule_module._scheduler_class()
    except ImportError as exc:
        checks["runtime_error"] = str(exc)
        return checks
    lr_values = {str(step): schedule_module.learning_rate(schedule, step) for step in probe}
    checks["lr"] = lr_values
    hold = tail["decay_start"]
    max_lr = float(schedule["max_lr"])
    final = float(schedule.get("lr_final", schedule["max_lr"]))
    ok = True
    if boundary + 1 <= hold:
        ok = ok and lr_values[str(boundary + 1)] == max_lr
    if str(hold) in lr_values:
        ok = ok and lr_values[str(hold)] == max_lr
    if hold + 1 <= updates and str(hold + 1) in lr_values:
        ok = ok and lr_values[str(hold + 1)] < max_lr
    ok = ok and lr_values[str(updates)] == final
    # Non-increasing through the checked tail.
    tail_values = [lr_values[str(s)] for s in probe if s > hold]
    ok = ok and all(a >= b for a, b in zip(tail_values, tail_values[1:]))
    checks["lr_sequence_verified"] = bool(ok)
    return checks


def make_plan(job_id: int, boundary: int, work_root: Path, new_root: Path,
              pkg: Path, data: Path, splice_path: Path, l1: Path,
              python: str | None = None, arm_dir: Path | None = None) -> dict:
    work_root = Path(work_root).resolve()
    new_root = Path(new_root).resolve()
    parent_arm = Path(arm_dir).resolve() if arm_dir else work_root / "arm"
    parent = check_arm(parent_arm)
    resolved = parent["resolved"]
    if resolved["execution"].get("world") != 1:
        raise ValueError("parent arm must be world 1")
    if boundary not in resolved["looks"] or boundary >= resolved["updates"]:
        raise ValueError("--boundary must be a non-final look in parent resolved.json")
    stage, ckpt, receipt = _check_boundary(work_root, boundary)
    if receipt.get("run_id") not in (None, parent["run_id"]):
        raise ValueError("boundary receipt belongs to a different parent run")
    splice = validate_splice_spec(json.loads(Path(splice_path).read_text()))
    data = Path(data).resolve()
    if Path(splice["base"]).resolve() != data:
        raise ValueError("splice base differs from --data")
    if splice["base_manifest_sha"] != resolved["data_sha"]:
        raise ValueError("splice base_manifest_sha differs from parent data_sha")
    if not Path(splice["overlay"]).is_dir():
        raise ValueError("splice overlay directory missing")
    load_overlay(splice, verify=True, mmap=True)

    parent_commit = resolved["model"]["commit"]
    lineage = validate_lineage({
        "parent_run_id": parent["run_id"],
        "parent_resolved_sha": parent["resolved_sha"],
        "parent_step": boundary,
        "parent_checkpoint_sha256": sha256_file(ckpt),
        "parent_trainer_commit": parent_commit,
        "schedule_tail": dict(DEFAULT_SCHEDULE_TAIL),
    })
    new_resolved = json.loads(json.dumps(resolved))
    new_resolved["data"]["splice"] = splice
    new_resolved["lineage"] = lineage
    new_resolved["run_id"] = run_id_of(new_resolved)
    new_arm = new_root / "arm"
    checks = _schedule_checks(lineage, new_resolved)

    looks = sorted(resolved["looks"])
    stages = []
    prev = boundary
    for stop in looks:
        if stop <= boundary:
            continue
        out = new_root / "run" / f"train{stop}"
        resume = new_root / "run" / f"train{prev}" / "checkpoints" / f"step-{prev:08d}.ckpt"
        cmd = [python or sys.executable, "-B", "-m", "training.fit",
               "--world", str(WORLD), "--arm-dir", str(new_arm),
               "--output", str(out), "--resume", str(resume),
               "--l1", str(Path(l1).resolve()), "--data", str(data),
               "--stop-after", str(stop)]
        stages.append({
            "stop_after": stop,
            "output": str(out),
            "resume": str(resume),
            "steps_seed": str(stage / "steps.jsonl") if not stages else None,
            "command": cmd,
            "env": {"PYTHONPATH": os.pathsep.join(filter(None, (str(Path(pkg).resolve()),
                                                               os.environ.get("PYTHONPATH")))),
                    "PYTHONDONTWRITEBYTECODE": "1"},
        })
        prev = stop
    parent_link = new_root / "run" / f"train{boundary}" / "checkpoints" / f"step-{boundary:08d}.ckpt"
    graph_bytes = (parent_arm / "model.keras.json").read_bytes()
    resolved_bytes = (json.dumps(new_resolved, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    new_binding_sha = sha256_bytes(graph_bytes + resolved_bytes)
    plan = {
        "mode": MODE,
        "world": WORLD,
        "world2_branch_disabled": True,
        "job_id": job_id,
        "boundary": boundary,
        "work_root": str(work_root),
        "new_root": str(new_root),
        "new_arm": str(new_arm),
        "parent_arm": str(parent_arm),
        "parent_checkpoint": str(ckpt),
        "parent_checkpoint_sha256": lineage["parent_checkpoint_sha256"],
        "parent_hardlink": str(parent_link),
        "parent_link_in_same_filesystem": ckpt.stat().st_dev == new_root.parent.stat().st_dev
        if new_root.parent.exists() else None,
        "pkg": str(Path(pkg).resolve()),
        "l1": str(Path(l1).resolve()),
        "data": str(data),
        "splice": splice,
        "lineage": lineage,
        "new_run_id": new_resolved["run_id"],
        "new_binding_sha": new_binding_sha,
        "first_update": boundary + 1,
        "stages": stages,
        "schedule_checks": checks,
        "actions": [
            f"verify job {job_id} name and stop at boundary {boundary} after receipt/checkpoint",
            f"scancel {job_id} and wait for Slurm to release it",
            f"hard-link {ckpt} -> {parent_link}",
            f"write new lineage arm {new_arm} (parent graph link + resolved.json with lineage/splice)",
            f"run next stage starting update {boundary + 1} (world {WORLD} only)",
        ],
    }
    # Verify in-memory new arm with check_arm semantics.
    return plan, new_resolved, parent


def _wait_slurm_gone(job_id: int, timeout: float = 600.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = subprocess.run(["squeue", "-h", "-j", str(job_id)],
                             capture_output=True, text=True, check=False)
        if not out.stdout.strip():
            return
        time.sleep(2.0)
    raise TimeoutError(f"Slurm job {job_id} still present after {timeout}s")


def apply_plan(plan: dict, new_resolved: dict, parent: dict, *,
               wait: bool = True, run_stages: bool = False,
               sync_new: bool = False) -> dict:
    job_id = plan["job_id"]
    if run_stages:
        allocation = os.environ.get("SLURM_JOB_ID")
        if not allocation or allocation == str(job_id):
            raise RuntimeError("--run requires a separate Slurm GPU allocation")
        # Use precisely the launcher's Python, working directory and site paths.
        # The planner can see Megatron in its own sys.path when the child cannot.
        first = plan["stages"][0]
        check = ("import torch, lightning.pytorch, training.fit\n"
                 "if not torch.cuda.is_available(): raise RuntimeError('GPU unavailable')\n")
        from n1data.megatron import PACKING
        if new_resolved["data"].get("packing") == PACKING:
            check += "from n1data.megatron import check_version\ncheck_version()\n"
        subprocess.run([first["command"][0], "-B", "-c", check], cwd=plan["pkg"],
                       env=dict(os.environ, **first["env"]), check=True)
    # Verify the expected job name when squeue knows it.
    info = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%j"],
                          capture_output=True, text=True, check=False)
    name = info.stdout.strip()
    if name and name != "n1-compass-main":
        raise RuntimeError(f"job {job_id} is {name!r}, not n1-compass-main")
    subprocess.run(["scancel", str(job_id)], check=True)
    if wait:
        _wait_slurm_gone(job_id)
    new_root = Path(plan["new_root"])
    parent_link = Path(plan["parent_hardlink"])
    parent_link.parent.mkdir(parents=True, exist_ok=True)
    src = Path(plan["parent_checkpoint"])
    if parent_link.exists():
        if not os.path.samefile(src, parent_link):
            raise RuntimeError("existing parent path is not the verified hard-link")
    else:
        os.link(src, parent_link)
    if plan["stages"]:
        first = plan["stages"][0]
        first_out = Path(first["output"])
        first_out.mkdir(parents=True, exist_ok=True)
        steps_dest = first_out / "steps.jsonl"
        steps_seed = first.get("steps_seed")
        if not steps_dest.exists() and steps_seed and Path(steps_seed).is_file():
            bind_trace(steps_dest, Path(steps_seed), plan["boundary"])
        for later in plan["stages"][1:]:
            prev_out = Path(later["resume"]).parents[1]
            later["steps_seed"] = str(prev_out / "steps.jsonl")
    new_arm = Path(plan["new_arm"])
    new_arm.mkdir(parents=True, exist_ok=True)
    graph_src = Path(plan["parent_arm"]) / "model.keras.json"
    graph = new_arm / "model.keras.json"
    if not graph.exists():
        graph.symlink_to(graph_src.resolve())
    elif sha256_file(graph) != parent["graph_sha"]:
        raise RuntimeError("existing child graph differs from parent")
    atomic_json(new_arm / "resolved.json", new_resolved)
    checked = check_arm(new_arm)
    if checked["run_id"] != plan["new_run_id"]:
        raise RuntimeError("new arm run_id differs from plan")
    plan["new_binding_sha"] = checked["binding_sha"]
    if sync_new:
        atomic_json(new_root / "cutover-plan.json", plan)
    results = []
    if run_stages:
        for stage in plan["stages"]:
            stage_out = Path(stage["output"])
            stage_out.mkdir(parents=True, exist_ok=True)
            steps_dest = stage_out / "steps.jsonl"
            if not steps_dest.exists() and stage.get("steps_seed") and Path(stage["steps_seed"]).is_file():
                bind_trace(steps_dest, Path(stage["steps_seed"]), int(Path(stage["resume"]).parents[1].name.removeprefix("train")))
            env = dict(os.environ, **stage["env"])
            subprocess.run(stage["command"], env=env, cwd=plan["pkg"], check=True)
            results.append({"stop_after": stage["stop_after"], "status": "ran"})
    return {"plan": plan, "results": results}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-id", required=True, type=int)
    p.add_argument("--boundary", type=int, default=425984)
    p.add_argument("--work-root", required=True, type=Path)
    p.add_argument("--new-root", required=True, type=Path)
    p.add_argument("--pkg", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--splice", required=True, type=Path)
    p.add_argument("--l1", required=True, type=Path)
    p.add_argument("--arm-dir", type=Path)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--apply", action="store_true", help="perform scancel/window/hard-link/arm writes")
    p.add_argument("--run", action="store_true", help="with --apply, execute the new stage commands")
    p.add_argument("--no-wait", action="store_true")
    args = p.parse_args(argv)
    plan, new_resolved, parent = make_plan(
        args.job_id, args.boundary, args.work_root, args.new_root,
        args.pkg, args.data, args.splice, args.l1, python=args.python,
        arm_dir=args.arm_dir)
    if args.apply:
        out = apply_plan(plan, new_resolved, parent, wait=not args.no_wait,
                         run_stages=args.run)
        print(json.dumps(out, sort_keys=True))
    else:
        print(json.dumps({"dry_run": True, "plan": plan}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
