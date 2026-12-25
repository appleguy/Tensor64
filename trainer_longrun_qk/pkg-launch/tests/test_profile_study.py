"""Tiny local contracts. No GPU, production data, scheduler or remote tracker."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import pytest

from training.fit import execution_path
from training.identity import check_arm
from training.lineage import check_lineage_identity
from training.profile_study import CARDS, MODES, PACKAGE, SHAPES, Study

BASE = PACKAGE / "inputs/ctrl"


@pytest.mark.parametrize("card", CARDS)
def test_resolve(tmp_path, card):
    study = Study(card, str(BASE), sys.executable, "a"*40, ["compact", "transpose", "muon"], list(SHAPES))
    ids = set()
    for shape, spec in SHAPES.items():
        for mode, delta in MODES.items():
            folder = tmp_path / shape / mode / "arm"
            recipe = study.prepare(shape, mode, folder)
            arm = check_arm(folder)
            ids.add(arm["run_id"])
            env = recipe["env"]
            assert int(env["T64_MICRO_ROWS"]) == recipe["data"]["micro_rows"] == CARDS[card].micro
            assert int(env["T64_TOPK"]) == spec.topk
            assert (env.get("T64_ATTN_GATE") == "head") == spec.gate
            if mode == "ctl":
                control = env
            assert env == {**control, **delta}
    assert len(ids) == 8
    with patch.object(Study, "invoke") as invoke:
        study.profile("wide", "ctl", tmp_path / "wide/ctl", None)
        args = invoke.call_args.args
        assert args[args.index("--skip")+1] == CARDS[card].skip
        assert invoke.call_args.kwargs["T64S_PAIR_STATE"] == "1"


def test_execution_and_old_checkpoint():
    from n1stack.manifest import _SOURCE_SHA256, GATED_MODEL
    lib = SimpleNamespace(model=SimpleNamespace(TOPK=8, ATTN_GATE=True),
                          distributed=SimpleNamespace(RF=SimpleNamespace(ENGRAM_SITE2=False)))
    assert execution_path(lib, "keras") == ("native", ["T64_TOPK", "T64_ATTN_GATE"])
    assert execution_path(lib, "keras", chat=True) == ("keras", [])
    old = dict(engine="keras", sources=_SOURCE_SHA256, seed=73)
    new = dict(engine="native", requested_engine="keras", seed=73,
               sources={**_SOURCE_SHA256, "model.py": GATED_MODEL})
    check_lineage_identity(old, new, None)
    with pytest.raises(RuntimeError):
        check_lineage_identity(dict(old, seed=74), new, None)


def test_real_lightning_resume(tmp_path, monkeypatch):
    """Real FullN1, ranked_step, Muon, AdamW, sparse RowAdam. Two tiny CE updates."""
    monkeypatch.setenv("T64_OPT", "muon")
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
    monkeypatch.syspath_prepend(str(PACKAGE.parent / "work/trainer_core"))
    monkeypatch.syspath_prepend(str(PACKAGE.parents[1]))
    import torch
    from torch import nn
    import numpy as np
    import lightning.pytorch as pl
    from l1 import distributed, model, train
    from training.module import FullN1
    from tools.profile_training import Probe, snapshot

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(4, 4)
            self.engram = nn.Module()
            self.engram.rows = nn.Embedding(4, 4, sparse=True)
            self.out = nn.Linear(4, 4)
            self.register_buffer("route_ema", torch.zeros(1, 2))

        def forward(self, x, seg, pos):
            return self.out(self.embedding(x) + self.engram.rows(x)), torch.ones_like(self.route_ema, dtype=torch.long)

        def balance(self, loads):
            self.route_ema.add_(loads)

    class Hooks(pl.Callback):
        def on_before_backward(self, trainer, pl_module, loss):
            self.calls += 1

    def fit(name, stop, resume=None):
        torch.manual_seed(73)
        base = Tiny()
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        dense, sparse, params = train.optimizers(base)
        lib = SimpleNamespace(model=model, distributed=distributed,
                              schedule=SimpleNamespace(learning_rate=lambda *_: 0.001))
        rows = np.array([[[1, 2], [2, 3], [0, 0], [0, 1], [1, 1]]] * 4)
        m = FullN1(base=base, dense=dense, sparse=sparse, params=params, lib=lib, data=rows,
                   rows=2, micro=1, schedule={}, identity={"seed": 73}, output=folder, export_meta={},
                   checkpoint_every=2, stop_at=stop, updates=2, resume_path=resume)
        probe = Probe(SimpleNamespace(out=folder, skip=1, clean=1, events=1, trace=1))
        hooks = Hooks()
        hooks.calls = 0
        with probe.cleanup:
            probe.optimizer_hooks(dense.muon, "muon")
            probe.optimizer_hooks(dense.adamw, "adamw")
            trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1, precision="32-true",
                                 callbacks=[hooks], logger=False, enable_checkpointing=False,
                                 enable_progress_bar=False, enable_model_summary=False)
            trainer.fit(m, ckpt_path=resume, weights_only=False)
        assert hooks.calls == 2 * len(m.history)
        assert not probe.active
        assert m.sparse.t.sum() > 0
        return m

    reference = fit("full", 2)
    first = fit("split", 1)
    resumed = fit("split", 2, first.last_checkpoint)
    assert snapshot(resumed) == snapshot(reference)
    assert resumed.history[-1]["loss"] == reference.history[-1]["loss"]
    assert resumed.progress == reference.progress
