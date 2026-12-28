"""A managed Lightning restart is a process boundary inside one stage."""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def test_only_exact_success_requests_restart():
    from training.module import _check_release

    command = "/path with spaces/check"
    with patch("training.module.subprocess.run") as run:
        for code, stdout, wanted in [(0, b"upgrade", True), (0, b"upgrade\n", False),
                                     (0, b"", False), (1, b"upgrade", False)]:
            run.return_value = subprocess.CompletedProcess([], code, stdout)
            assert _check_release(command, 7) is wanted
            run.assert_called_with([command, "7"], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, timeout=30, check=False)
        for error in [FileNotFoundError(), subprocess.TimeoutExpired(command, 30)]:
            run.side_effect = error
            assert not _check_release(command, 7)


def test_managed_stage_exit_and_resume(tmp_path, monkeypatch):
    """Real CLI, Lightning, Muon, AdamW, sparse row state and local MLflow."""
    monkeypatch.setenv("T64_OPT", "muon")
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
    monkeypatch.setenv("T64_DATA_PREFETCH", "1")
    monkeypatch.setenv("T64_MLFLOW_OFFLINE", "1")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    for name in ("N1_CHECK_RELEASE", "N1_MLFLOW_RUN_ID", "RECOVERY_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "work/trainer_core"))
    import numpy as np
    import torch
    from torch import nn
    from l1 import distributed, train
    from n1data import indexed
    from training import fit, mlflow_hook, trace

    class Tiny(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.embedding = nn.Embedding(4, 4)
            self.engram = nn.Module()
            self.engram.rows = nn.Embedding(4, 4, sparse=True)
            self.out = nn.Linear(4, 4)
            self.register_buffer("route_ema", torch.zeros(1, 2))

        def forward(self, x, seg, pos):
            y = self.embedding(x) + self.engram.rows(x)
            return self.out(y), torch.ones_like(self.route_ema, dtype=torch.long)

        def balance(self, loads):
            self.route_ema.add_(loads)

    # Only the sealed large model and resident data are substituted.
    lib = SimpleNamespace(model=SimpleNamespace(R1=Tiny, TOPK=2), distributed=distributed,
                          train=train, pins={}, schedule=SimpleNamespace(learning_rate=lambda _, i: i * 0.001))
    rows = np.array([[[i % 4, 2], [2, i % 4], [0, 0], [0, 1], [1, 1]] for i in range(10)])
    cfg = dict(study="tiny", arm="mem", run_id="a" * 64, model={"commit": "example"},
               seed=73, updates=4, looks=[1, 4], env={"T64_ENGRAM_LR": str(distributed.RF.ENGRAM_LR)},
               execution=dict(world=1, checkpoint_every=2),
               optimizer=dict(schedule="constant", lr=0.001, start_step=1, warmup=0),
               data=dict(global_rows=2, micro_rows=1, packing=indexed.PACKING))
    arm = dict(resolved=cfg, arm=cfg["arm"], run_id=cfg["run_id"], graph_sha="b"*64,
               binding_sha="c"*64, resolved_sha="d"*64, revision={})
    monkeypatch.setattr(fit, "check_arm", lambda *_: arm)
    monkeypatch.setattr(fit, "check_data", lambda *a, **kw: dict(manifest_sha="e"*64))
    monkeypatch.setattr(fit, "load_trainer", lambda *a, **kw: lib)
    monkeypatch.setattr(indexed, "open_rows", lambda *_: rows)

    def start(out, step, *extra):
        fit.main(["--accelerator", "cpu", "--arm-dir", ".", "--l1", ".", "--data", ".",
                  "--output", str(out), "--stop-after", str(step), *extra])

    uninterrupted = tmp_path / "reference"
    parent, out = tmp_path / "train1", tmp_path / "train4"
    start(parent, 1)
    args = ("--resume", str(parent / "checkpoints/step-00000001.ckpt"))
    for folder in (uninterrupted, out):
        folder.mkdir()
        trace.bind(folder / "steps.jsonl", parent / "steps.jsonl", 1)
    start(uninterrupted, 4, *args)

    checker = tmp_path / "check release"
    checker.write_text('#!/bin/sh\nset -eu\ntest "$#" = 1\necho "$1" >> calls\ntest -f train4/recovery/active.json\n'
                       'test -s "train4/recovery/step-$(printf %08d "$1").ckpt"\n'
                       'printf %s upgrade\n')
    checker.chmod(0o700)
    monkeypatch.setenv("N1_CHECK_RELEASE", str(checker))
    with pytest.raises(SystemExit) as result:
        start(out, 4, *args)
    assert result.value.code == 75
    assert (tmp_path / "calls").read_text() == "2\n"
    assert not any((out / f).exists() for f in ("receipt.json", "export", "checkpoints"))
    marker = out / "recovery/active.json"
    active = json.loads(marker.read_text())
    assert active["progress"][:2] == [4, 2]
    assert [r["step"] for r in map(json.loads, (out / "steps.jsonl").read_text().splitlines())] == [2]
    tracking = out / mlflow_hook.MARKER
    run_id = json.loads(tracking.read_text())["run_id"]
    client = mlflow_hook._import().tracking.MlflowClient(mlflow_hook.uri_for(out))
    assert client.get_run(run_id).info.status == "RUNNING"

    monkeypatch.setenv("N1_MLFLOW_RUN_ID", "other")
    with pytest.raises(RuntimeError, match="N1_MLFLOW_RUN_ID"):
        start(out, 4, *args)
    monkeypatch.setenv("N1_MLFLOW_RUN_ID", run_id)
    start(out, 4, *args)
    assert (tmp_path / "calls").read_text() == "2\n"
    assert not marker.exists() and not tracking.exists()
    original = json.loads((uninterrupted / "receipt.json").read_text())
    final = json.loads((out / "receipt.json").read_text())
    assert final["recovery"]["resumed"]["checkpoint_sha256"] == active["sha256"]
    assert final["restart"] == active["restart"]
    assert client.get_run(run_id).info.status == "FINISHED"
    assert client.get_run(run_id).data.tags["tensor64.receipt_step"] == "4"
    for k in ("run_id", "progress", "losses", "rng", "model_state_sha256", "restart"):
        assert final[k] == original[k]
    saved, control = [torch.load(r["lightning_ckpt"], weights_only=False) for r in (final, original)]
    for key in ("state_dict", "optimizer_states"):
        torch.testing.assert_close(saved[key], control[key], rtol=0, atol=0)
    for key in ("identity", "progress", "next_batch"):
        assert saved["n1"].pop(key) == control["n1"].pop(key)
    torch.testing.assert_close(saved["n1"], control["n1"], rtol=0, atol=0)
    assert [json.loads(s)["batch_sha256"] for s in (out / "steps.jsonl").read_text().splitlines()] == [
        json.loads(s)["batch_sha256"] for s in (uninterrupted / "steps.jsonl").read_text().splitlines()]
