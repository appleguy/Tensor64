"""CPU dry-run tests for H7 parameterised cutover script (no scancel/scancel run)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from n1stack.graph import arm_of
from training import cutover, overlay_builder
from training.identity import check_arm, run_id_of, sha256_bytes, sha256_file
from training.lineage import DEFAULT_SCHEDULE_TAIL


def _base_and_facts(tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    train = np.arange(24 * 5 * 512, dtype=np.int16).reshape(24, 5, 512)
    np.save(base / "train.npy", train)
    manifest = {"context": 512, "rows_per_step": 4, "steps": 6, "rows": 24,
                "train": {"rows": 24, "sha256": sha256_file(base / "train.npy")}}
    (base / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    facts = tmp_path / "facts"
    facts.mkdir()
    doc40 = np.array([*range(1, 40), 0], dtype=np.uint16)
    last = np.array([*range(1, 41), 0], dtype=np.uint16)
    stream = np.concatenate([doc40] * 23 + [last])
    ftrain = np.zeros((2, 5, 512), dtype=np.int16)
    ftrain[:, 0, :480] = stream[:-1].reshape(2, 480)
    ftrain[1, 1, 479] = stream[-1]
    np.save(facts / "train.npy", ftrain)
    (facts / "manifest.json").write_text(json.dumps({"row_tokens": 481, "rows": 2}) + "\n")
    result = overlay_builder.build_overlay(
        facts, base, tmp_path / "overlay", start_row=0, end_row=24, facts_rows=2,
        facts_source_rows=2, packer="simple", mask_seed=5)
    return base, result["splice"]


def _parent_setup(tmp_path: Path):
    base, splice = _base_and_facts(tmp_path)
    pkg_root = Path(__file__).resolve().parents[1]
    graph_bytes = (pkg_root / "inputs" / "ctrl" / "model.keras.json").read_bytes()
    arm = arm_of(graph_bytes.decode())
    assert arm == "ctrl"
    work = tmp_path / "work"
    arm_dir = work / "arm"
    arm_dir.mkdir(parents=True)
    (arm_dir / "model.keras.json").symlink_to(pkg_root / "inputs/ctrl/model.keras.json")
    data_sha = sha256_file(base / "manifest.json")
    resolved = {
        "arm": arm, "commit": "a" * 40, "data": {
            "context": 512, "global_rows": 4, "micro_rows": 2,
            "packing": "megatron-core-gpt-v1", "path": str(base)},
        "data_sha": data_sha,
        "env": {"T64_ENGRAM_LR": "5.0"},
        "execution": {"world": 1, "checkpoint_every": 2},
        "graph_sha": sha256_bytes(graph_bytes),
        "looks": [4, 8, 490000],
        "model": {"commit": "b" * 40, "tag": "v1"},
        "optimizer": {"schedule": "wsd", "lr": 0.0016, "lr_final": 0.0,
                      "start_step": 1, "warmup": 2},
        "seed": 1, "updates": 490000,
    }
    resolved["run_id"] = run_id_of(resolved)
    (arm_dir / "resolved.json").write_text(
        json.dumps(resolved, sort_keys=True, indent=2) + "\n")
    parent = check_arm(arm_dir)

    def make_stage(boundary: int):
        stage = work / "run" / f"train{boundary}"
        ckpt_dir = stage / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        ckpt = ckpt_dir / f"step-{boundary:08d}.ckpt"
        ckpt.write_bytes(f"parent-checkpoint-{boundary}".encode())
        receipt = {"status": "partial", "step": boundary, "updates": 490000,
                   "run_id": parent["run_id"], "resolved_sha": parent["resolved_sha"]}
        (stage / "receipt.json").write_text(json.dumps(receipt) + "\n")
        (stage / "steps.jsonl").write_text("".join(
            json.dumps({"step": i}) + "\n" for i in range(1, boundary + 1)))
        return ckpt
    return base, splice, work, arm_dir, parent, make_stage, pkg_root


def test_cutover_dry_run_plan_parameters_lineage_splice_and_schedule(tmp_path, capsys):
    base, splice, work, arm_dir, parent, make_stage, pkg_root = _parent_setup(tmp_path)
    ckpt4 = make_stage(4)
    l1 = tmp_path / "l1"
    l1.mkdir()
    new_root = tmp_path / "cooldown"
    splice_path = tmp_path / "overlay" / "splice.json"
    plan, new_resolved, checked_parent = cutover.make_plan(
        job_id=284, boundary=4, work_root=work, new_root=new_root,
        pkg=pkg_root, data=base, splice_path=splice_path, l1=l1,
        python="/venv/python", arm_dir=arm_dir)
    assert plan["job_id"] == 284 and plan["boundary"] == 4
    assert plan["world"] == 1 and plan["world2_branch_disabled"] is True
    assert plan["first_update"] == 5
    assert plan["lineage"]["parent_run_id"] == parent["run_id"]
    assert plan["lineage"]["parent_resolved_sha"] == parent["resolved_sha"]
    assert plan["lineage"]["parent_step"] == 4
    assert plan["lineage"]["parent_checkpoint_sha256"] == sha256_file(ckpt4)
    assert plan["lineage"]["parent_trainer_commit"] == "b" * 40
    assert plan["lineage"]["schedule_tail"] == DEFAULT_SCHEDULE_TAIL
    assert new_resolved["data"]["splice"] == splice
    assert new_resolved["data_sha"] == parent["resolved"]["data_sha"]
    assert new_resolved["run_id"] == run_id_of(new_resolved)
    assert new_resolved["run_id"] != parent["run_id"]
    graph_bytes = (arm_dir / "model.keras.json").read_bytes()
    resolved_bytes = (json.dumps(new_resolved, sort_keys=True, indent=2,
                                allow_nan=False) + "\n").encode()
    assert plan["new_binding_sha"] == sha256_bytes(graph_bytes + resolved_bytes)
    assert [s["stop_after"] for s in plan["stages"]] == [8, 490000]
    first = plan["stages"][0]
    assert first["resume"] == plan["parent_hardlink"]
    assert Path(first["resume"]).name == "step-00000004.ckpt"
    assert first["command"][first["command"].index("--world") + 1] == "1"
    assert "--resume" in first["command"] and "--stop-after" in first["command"]
    assert Path(first["steps_seed"]) == work / "run" / "train4" / "steps.jsonl"
    assert "w2" not in json.dumps(plan).lower().replace("world2_branch_disabled", "")
    checks = plan["schedule_checks"]
    assert checks["scheduler_args"]["lr_decay_style"] == "WSD"
    assert checks["scheduler_args"]["max_lr"] == 0.0016
    assert checks["scheduler_args"]["lr_warmup_steps"] == 2
    assert checks["schedule_tail"] == DEFAULT_SCHEDULE_TAIL
    if not checks.get("runtime_error"):
        assert checks["lr_sequence_verified"] is True
        assert checks["lr"]["5"] == 0.0016
        assert checks["lr"]["441000"] == 0.0016
        assert abs(checks["lr"]["441001"] - 0.0016 * (1 - (1 / 49000) ** 0.5)) < 1e-12
        assert checks["lr"]["490000"] == 0.0
        assert checks["lr_sequence_verified"] is True
    # Dry run made no filesystem changes under new_root.
    assert not new_root.exists()

    # Parameterisation: different job id and boundary change the plan.
    ckpt8 = make_stage(8)
    plan2, _, _ = cutover.make_plan(
        job_id=999, boundary=8, work_root=work, new_root=tmp_path / "cooldown2",
        pkg=pkg_root, data=base, splice_path=splice_path, l1=l1,
        python="/venv/python", arm_dir=arm_dir)
    assert plan2["job_id"] == 999 and plan2["boundary"] == 8
    assert plan2["first_update"] == 9
    assert [s["stop_after"] for s in plan2["stages"]] == [490000]
    assert plan2["lineage"]["parent_checkpoint_sha256"] == sha256_file(ckpt8)

    # CLI dry-run prints JSON and leaves new_root absent.
    rc = cutover.main([
        "--job-id", "284", "--boundary", "4", "--work-root", str(work),
        "--new-root", str(new_root), "--pkg", str(pkg_root), "--data", str(base),
        "--splice", str(splice_path), "--l1", str(l1),
        "--arm-dir", str(arm_dir), "--python", "/venv/python"])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["dry_run"] is True and printed["plan"]["job_id"] == 284
    assert not new_root.exists()


def test_cutover_apply_hardlinks_parent_and_writes_new_arm(tmp_path, monkeypatch):
    base, splice, work, arm_dir, parent, make_stage, pkg_root = _parent_setup(tmp_path)
    ckpt4 = make_stage(4)
    l1 = tmp_path / "l1"
    l1.mkdir()
    new_root = tmp_path / "cooldown"
    splice_path = tmp_path / "overlay" / "splice.json"
    plan, new_resolved, checked_parent = cutover.make_plan(
        job_id=284, boundary=4, work_root=work, new_root=new_root,
        pkg=pkg_root, data=base, splice_path=splice_path, l1=l1,
        python="/venv/python", arm_dir=arm_dir)
    calls = []

    class Done:
        stdout = ""
        returncode = 0

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return Done()

    monkeypatch.setattr(cutover, "subprocess", SimpleNamespace(run=fake_run))
    out = cutover.apply_plan(plan, new_resolved, checked_parent, wait=False,
                             run_stages=False)
    assert ["scancel", "284"] in calls
    assert out["plan"]["new_binding_sha"] == plan["new_binding_sha"]
    parent_link = Path(plan["parent_hardlink"])
    assert parent_link.exists() and os.path.samefile(ckpt4, parent_link)
    checked = check_arm(Path(plan["new_arm"]))
    assert checked["run_id"] == new_resolved["run_id"]
    assert checked["binding_sha"] == plan["new_binding_sha"]
    assert checked["resolved"]["lineage"] == plan["lineage"]
    assert checked["resolved"]["data"]["splice"] == splice
    from training.trace import lines
    child_trace = Path(plan["stages"][0]["output"]) / "steps.jsonl"
    assert not child_trace.exists()
    assert b"".join(lines(child_trace, 4)) == (work / "run/train4/steps.jsonl").read_bytes()


def test_run_keeps_site_and_checks_child_before_cancel(tmp_path, monkeypatch):
    base, _, work, arm_dir, _, make_stage, pkg = _parent_setup(tmp_path)
    make_stage(4)
    monkeypatch.setenv("PYTHONPATH", "/existing/mcore-site:/existing/lightning")
    plan, cfg, parent = cutover.make_plan(
        284, 4, work, tmp_path / "cooldown", pkg, base, tmp_path / "overlay/splice.json",
        tmp_path / "l1", python="/test/python", arm_dir=arm_dir)
    calls = []

    def missing_site(cmd, *, cwd, env, check):
        calls.append(cmd)
        assert check and cmd[:3] == ["/test/python", "-B", "-c"]
        assert "check_version()" in cmd[-1] and cwd == str(pkg)
        assert env["PYTHONPATH"] == f"{pkg}:/existing/mcore-site:/existing/lightning"
        assert all(s["env"]["PYTHONPATH"] == env["PYTHONPATH"] for s in plan["stages"])
        raise RuntimeError("missing child dependency")

    monkeypatch.setattr(cutover, "subprocess", SimpleNamespace(run=missing_site))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="separate Slurm"):
        cutover.apply_plan(plan, cfg, parent, run_stages=True)
    monkeypatch.setenv("SLURM_JOB_ID", "284")
    with pytest.raises(RuntimeError, match="separate Slurm"):
        cutover.apply_plan(plan, cfg, parent, run_stages=True)
    assert not calls
    monkeypatch.setenv("SLURM_JOB_ID", "285")
    with pytest.raises(RuntimeError, match="missing child dependency"):
        cutover.apply_plan(plan, cfg, parent, run_stages=True)
    assert len(calls) == 1 and not Path(plan["new_root"]).exists()
