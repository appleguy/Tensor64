"""CPU fixtures for the production DAG's fresh arm and stage handoffs."""
import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

from mlflow.tracking import MlflowClient
import pytest

from training import longrun
from training.identity import check_arm, sha256_file
from training.mlflow_hook import _stage_control

BASE = longrun.PACKAGE / "inputs/ctrl"


def test_linked_launcher_keeps_the_selected_package(tmp_path):
    package = tmp_path / "pkg-launch"
    launcher = package / "training/longrun.py"
    launcher.parent.mkdir(parents=True)
    launcher.symlink_to(longrun.__file__)
    view = runpy.run_path(str(launcher), run_name="training.linked_launcher")
    recipe = view["Recipe"](env={}, looks=[256, 8192], parent_step=None, stop=8192)
    first = recipe.environment()["PYTHONPATH"].split(os.pathsep)[0]
    assert Path(first) == package.resolve()
    assert view["L1"] == tmp_path.resolve() / "work/trainer_core/l1"


def setup_run(tmp_path, **overrides):
    recipe = dict(parent_step=None, env=dict(T64_ENGRAM_O3_BITS=22, T64_EXPERTS=64,
                  T64_EXPERT_HIDDEN=256, T64_TOPK=8, T64_ATTN_GATE="head",
                  T64_ATTN_GATE_START="fresh", T64_MUON_FAST=1), looks=[2048, 4096],
                  role="treatment", control_run_id="a"*64)
    recipe.update(overrides)
    spec = tmp_path / "recipe.json"
    spec.write_text(json.dumps(recipe))
    longrun.prepare(BASE, spec, tmp_path)
    return check_arm(tmp_path / "arm")


def test_fresh_wide_finish_and_links(tmp_path):
    base = check_arm(BASE)
    data = base["resolved"]["data"]
    overlay = dict(base=data["path"], base_manifest_sha=base["resolved"]["data_sha"],
                   overlay="fixture", overlay_sha256="b"*64, positions_sha256="c"*64,
                   start_row=2048 * data["global_rows"])
    (tmp_path / "splice.json").write_text(json.dumps(overlay))
    arm = setup_run(tmp_path, finish=str(tmp_path))
    assert arm["graph"] == base["graph"]
    result = arm["resolved"]
    assert result["data"]["splice"] == overlay
    assert result["env"]["T64_EXPERT_HIDDEN"] == "256"
    assert result["env"]["T64_ATTN_GATE"] == "head"
    assert "lineage" not in result and result["run_id"] != base["run_id"]
    assert (tmp_path / "next.sha256").read_text().split()[0] == sha256_file(tmp_path / "next.json")
    with pytest.raises(ValueError, match="parent_step"):
        setup_run(tmp_path, parent_step=2048)
    with pytest.raises(ValueError, match="boundary"):
        setup_run(tmp_path, finish=str(tmp_path), looks=[4096])


def test_stage_trace_resume_and_preserve_failed_receipt(tmp_path):
    arm = setup_run(tmp_path)
    calls = []

    def fit(args, *, env, check):
        assert args[1:4] == ["-B", "-m", "training.fit"] and check
        assert env["TENSOR64_CONTROL_ARM_ID"] == "a"*64
        assert "TENSOR64_CONTROL_RUN_ID" not in env
        out = Path(args[args.index("--output")+1])
        stop = int(args[args.index("--stop-after")+1])
        calls.append(stop)
        if stop == 4096:
            assert Path(args[args.index("--resume")+1]) == out.parent / "train2048" / longrun.checkpoint(2048)
            assert not (out / "steps.jsonl").exists()
            assert json.loads((out / "steps.parent.json").read_text())["step"] == 2048
        else:
            assert "--resume" not in args
        (out / "steps.jsonl").write_text("".join(json.dumps({"step": i}) + "\n"
                                               for i in range(max(1, stop - 2047), stop + 1)))
        ckpt = out / longrun.checkpoint(stop)
        ckpt.parent.mkdir()
        ckpt.touch()
        export = out / "export.pt"
        export.touch()
        (out / "receipt.json").write_text(json.dumps(dict(status="complete", step=stop,
            run_id=arm["run_id"], resolved_sha=arm["resolved_sha"], data_digest=arm["resolved"]["data_sha"],
            lightning_ckpt=str(ckpt), export=str(export), export_sha256=sha256_file(export))))

    with patch.object(longrun, "subprocess") as process:
        process.run.side_effect = fit
        for step in (2048, 4096, 4096):
            longrun.stage(tmp_path, "trainer", step, BASE)
            assert (tmp_path / f"run/train{step}/files.sha256").exists()
        receipt = tmp_path / "run/train4096/receipt.json"
        receipt.write_text("{}")
        with pytest.raises(RuntimeError, match="Invalid training receipt"):
            longrun.stage(tmp_path, "trainer", 4096, BASE)
        assert receipt.read_text() == "{}"
    assert calls == [2048, 4096]
    (tmp_path / "next.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed recipe"):
        longrun.stage(tmp_path, "trainer", 4096, BASE)


def test_fresh_micro_rows_are_bound_before_identity(tmp_path):
    base = check_arm(BASE)
    arm = setup_run(tmp_path, micro_rows=16)
    assert arm["resolved"]["data"] == {**base["resolved"]["data"], "micro_rows": 16}
    assert arm["resolved"]["env"]["T64_MICRO_ROWS"] == "16"
    with pytest.raises(ValueError, match="divide the global batch"):
        setup_run(tmp_path, micro_rows=15)
    with pytest.raises(ValueError, match="conflicts"):
        setup_run(tmp_path, micro_rows=16, env={"T64_ENGRAM_O3_BITS": 22, "T64_MICRO_ROWS": 32})


def test_logical_control_selects_unique_completed_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = MlflowClient(tracking_uri=(tmp_path / "store").as_uri())
    experiment = client.create_experiment("stages")
    arm = "b"*64
    tags = {"tensor64.run_id": arm, "tensor64.tracking": "complete"}
    for stage in ("train2048", "train4096"):
        tags["tensor64.stage"] = stage
        run = client.create_run(experiment, tags=tags)
        client.set_terminated(run.info.run_id)
        assert _stage_control(client, experiment, arm, stage) == run.info.run_id
    client.set_terminated(client.create_run(experiment, tags=tags).info.run_id)
    assert _stage_control(client, experiment, arm, stage) is None
