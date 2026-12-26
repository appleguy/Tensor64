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
        for mode in ["ctl", *study.candidates]:
            delta = MODES[mode]
            folder = tmp_path / shape / mode / "arm"
            recipe = study.prepare(shape, mode, folder)
            arm = check_arm(folder)
            ids.add(arm["run_id"])
            stop = min(CARDS[card].stop, recipe["updates"])
            assert recipe["looks"] == [stop]
            assert 61 < recipe["execution"]["checkpoint_every"] <= stop
            assert recipe["profile"]["declared_revision"] == study.revision
            assert len(recipe["profile"]["profiler_sha256"]) == 64
            env = recipe["env"]
            assert int(env["T64_MICRO_ROWS"]) == recipe["data"]["micro_rows"] == CARDS[card].micro
            assert int(env["T64_TOPK"]) == spec.topk
            assert (env.get("T64_ATTN_GATE") == "head") == spec.gate
            if mode == "ctl":
                control = env
            assert env == {**control, **delta}
    assert len(ids) == 8
    reuse = Study(card, str(BASE), sys.executable, "b"*40, ["retain"], ["wide"], kernels=True)
    assert reuse.prepare("wide", "retain", tmp_path / "extra")["env"]["T64_RAGGED_LAYOUT"] == "retain"
    with pytest.raises(ValueError):
        Study(card, str(BASE), sys.executable, "b"*40, ["retain"], ["cur"])
    with patch.object(Study, "invoke") as invoke:
        study.profile("wide", "ctl", tmp_path / "wide/ctl", None)
        args = invoke.call_args.args
        assert args[args.index("--skip")+1] == CARDS[card].skip
        assert args[args.index("--stop-after")+1] == stop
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


def test_wg_split_preserves_m1_control(tmp_path):
    from copy import deepcopy

    env = dict(T64_M1="1", T64_PASSES="3", T64_EXPERTS="128", T64_EXPERT_HIDDEN="128",
               T64_HYBRID_SHARED="64", T64_TOPK="16", T64_TILE="1", T64_RAGGED_LAYOUT="compact",
               T64_RAGGED_TUNE="1", T64_EXPERT_BF16_CACHE="1", T64_COMPILE_VISIT="1", T64_EXPERT_GAIN="5.657")
    recipe = dict(seed=73, updates=490000, optimizer={"lr": 0.0016}, env=env,
                  data=dict(global_rows=64, micro_rows=32, context=512, path="data"),
                  execution=dict(checkpoint_every=2048), model=dict(commit="old"))
    study = Study("4090", "base", sys.executable, "a" * 40, ["wg-split"], ["cur"])
    with patch("training.profile_study.check_arm",
               side_effect=lambda _: dict(run_id="m1", graph=b"graph", resolved=deepcopy(recipe))):
        ctl, split = [study.prepare("cur", mode, tmp_path / mode) for mode in ("ctl", "wg-split")]
        assert ctl["env"] == env
        assert split["env"] == {**env, "T64_RAGGED_WG_SPLIT": "1"}
        assert ctl["run_id"] != split["run_id"]
        for key in ("seed", "updates", "optimizer", "data"):
            assert ctl[key] == split[key] == recipe[key]
        env["T64_PASSES"] = "2"
        with pytest.raises(ValueError, match="M1-3P"):
            study.prepare("cur", "ctl", tmp_path / "wrong")


@pytest.mark.parametrize("precreated", [False, True])
def test_parent_profile_preserves_recipe_and_binds_trace(tmp_path, precreated):
    from training.identity import sha256_file
    from training.trace import local_start

    checkpoint = tmp_path / "step-00000002.ckpt"
    checkpoint.write_bytes(b"synthetic checkpoint")
    trace = tmp_path / "parent.jsonl"
    trace.write_text('{"step": 1}\n{"step": 2}\n')
    recipe = dict(seed=73, updates=100, looks=[2, 100],
                  data=dict(global_rows=64, micro_rows=32, context=512, path="data"),
                  env=dict(T64_COMPILE_VISIT="1", T64_ROUTE_ALL="1", T64_COMPILE_ROUTE="1",
                           T64_EXPERTS="128", T64_EXPERT_HIDDEN="128", T64_TOPK="16",
                           T64_HYBRID_SHARED="64", T64_RAGGED_TUNE="1", T64_EXPERT_BF16_CACHE="1"),
                  execution=dict(checkpoint_every=10),
                  model=dict(commit="old", tag="old"), commit="old",
                  lineage=dict(schedule_tail=dict(kind="wsd-linear", decay_start=90, decay_updates=10)))
    import copy
    arm = dict(run_id="old-run", resolved_sha="a" * 64, graph=b"synthetic graph")
    study = Study("4090", "base", sys.executable, "a" * 40, ["compact"], ["cur"],
                  parent_checkpoint=str(checkpoint), parent_trace=str(trace), parent_step=2, l1="l1")
    issued = []
    for mode in ("ctl", "compact"):
        with patch("training.profile_study.check_arm", return_value={**arm, "resolved": copy.deepcopy(recipe)}):
            issued.append(study.prepare("cur", mode, tmp_path / mode / "arm"))
    control, candidate = issued
    assert control["looks"] == candidate["looks"] == [2, 100]
    assert control["execution"] == candidate["execution"] == recipe["execution"]
    assert candidate["env"] == {**control["env"], "T64_RAGGED_LAYOUT": "compact"}
    assert control["lineage"]["parent_checkpoint_sha256"] == sha256_file(checkpoint)
    assert control["lineage"]["schedule_tail"] == recipe["lineage"]["schedule_tail"]
    if precreated:
        (tmp_path / "ctl/run").mkdir()  # The update_profile rule declares nested outputs.
    with patch("training.profile_study.check_arm", return_value={"resolved": control}), patch.object(Study, "invoke") as invoke:
        study.profile("cur", "ctl", tmp_path / "ctl", None)
        args = invoke.call_args.args
        assert args[args.index("--stop-after") + 1] == 100
        assert args[args.index("--resume") + 1] == str(checkpoint)
        assert "--pinned-parent" in args
    assert local_start(tmp_path / "ctl" / "run" / "steps.jsonl") == 2
    assert trace.read_text() == '{"step": 1}\n{"step": 2}\n'
    bad = copy.deepcopy(recipe)
    bad["env"]["T64_TOPK"] = "8"
    with patch("training.profile_study.check_arm", return_value={**arm, "resolved": bad}):
        with pytest.raises(ValueError, match="T64_TOPK"):
            study.prepare("cur", "ctl", tmp_path / "bad")
    with patch("training.profile_study.check_arm", return_value={"resolved": control}):
        with pytest.raises(RuntimeError, match="fresh profile"):
            study.profile("cur", "ctl", tmp_path / "ctl", None)


def test_diagnostic_never_writes_due_milestone(tmp_path):
    from unittest.mock import Mock
    from training.module import FullN1

    save = Mock()
    module = SimpleNamespace(progress={"step": 8}, history=[{"step": 8}],
                             model=SimpleNamespace(), output=tmp_path,
                             trainer=SimpleNamespace(is_global_zero=True, logger=None, should_stop=True),
                             checkpoint_every=4, stop_at=8, diagnostic_end=8,
                             save_milestone=save)
    FullN1.on_train_batch_end(module, None, None, 0)
    save.assert_not_called()
    assert (tmp_path / "steps.jsonl").read_text().strip() == '{"step": 8}'
    module.trainer.should_stop = False
    with pytest.raises(RuntimeError, match="callback did not stop"):
        FullN1.on_train_batch_end(module, None, None, 0)
    save.assert_not_called()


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

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if pl_module.diagnostic_end == pl_module.progress["step"]:
                trainer.should_stop = True

    def fit(name, stop, resume=None, diagnostic=False):
        torch.manual_seed(73)
        base = Tiny()
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        if diagnostic:
            from training.trace import bind
            bind(folder / "steps.jsonl", tmp_path / "split" / "steps.jsonl", 1)
        dense, sparse, params = train.optimizers(base)
        lib = SimpleNamespace(model=model, distributed=distributed,
                              schedule=SimpleNamespace(learning_rate=lambda *_: 0.001))
        rows = np.array([[[1, 2], [2, 3], [0, 0], [0, 1], [1, 1]]] * 4)
        m = FullN1(base=base, dense=dense, sparse=sparse, params=params, lib=lib, data=rows,
                   rows=2, micro=1, schedule={}, identity={"seed": 73}, output=folder, export_meta={},
                   checkpoint_every=2, stop_at=stop, updates=2, resume_path=resume,
                   diagnostic_end=stop if diagnostic else None)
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
    diagnostic = fit("diagnostic", 2, first.last_checkpoint, diagnostic=True)
    assert snapshot(diagnostic) == snapshot(reference)
    assert diagnostic.progress == reference.progress
    assert diagnostic.last_checkpoint is None
    assert not (tmp_path / "diagnostic" / "checkpoints").exists()


def test_paired_cli_with_local_mlflow(tmp_path, monkeypatch):
    import json
    from mlflow.tracking import MlflowClient
    from training import mlflow_hook
    monkeypatch.syspath_prepend(str(PACKAGE.parents[1]))
    from tools.trainspeed.test_compare_updates import ProfilePair

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("T64_MLFLOW_OFFLINE", raising=False)
    uri = (tmp_path / "tracking").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = MlflowClient(tracking_uri=uri)
    exp = client.create_experiment("paired test")
    fixture = ProfilePair()
    fixture.setUp()
    try:
        ids = []
        for root in fixture.roots:
            rid = client.create_run(exp).info.run_id
            ids.append(rid)
            record = json.loads((root / "summary.json").read_text())
            record.update(mlflow_run_id=rid, tokens_per_second_clean=12, seconds_per_update=dict(clean=1),
                          requested_layout=record["runtime"]["layout"], effective_muon="torch",
                          clean_targets_per_s=10)
            (root / "summary.json").write_text(json.dumps(record))
            for name in ("summary.md", "trace.json.gz", "smi.csv"):
                (root / name).touch()
            logger = SimpleNamespace(experiment=client, run_id=rid, _t64_out=root / "run")
            marker = logger._t64_out / mlflow_hook.MARKER
            marker.touch()
            mlflow_hook.finish_profile(logger, root, record)
            assert not marker.exists()
            client.set_terminated(rid)
        report = tmp_path / "paired.json"
        study = Study("3070", str(BASE), sys.executable, "a"*40, ["compact"], ["wide"])
        study.invoke("-m", "training.profile_study", *fixture.roots, report)
        assert json.loads(report.read_text())["candidate"]["mlflow_run_id"] == ids[1]
        assert client.get_run(ids[1]).data.tags["tensor64.control_run_id"] == ids[0]
        assert "profile/paired.json" in {a.path for a in client.list_artifacts(ids[1], "profile")}
    finally:
        fixture.doCleanups()


def test_gate_migration_uses_real_optimizer_groups(monkeypatch):
    """The added groups go last. A second load cannot scale the projection twice."""
    monkeypatch.setenv("T64_OPT", "muon")
    monkeypatch.syspath_prepend(str(PACKAGE.parent / "work/trainer_core"))
    import torch
    from torch import nn
    from l1 import model, train
    from training.attn_gate import graft

    net = nn.Module()
    net.embedding = nn.Embedding(4, 4)
    net.engram = nn.Module()
    net.engram.rows = nn.Embedding(4, 4, sparse=True)
    net.block = nn.Module()
    attn = net.block.attention = model.Attention()
    old, _, _ = train.optimizers(net)
    weight = attn.o.weight.detach().clone()
    old.muon.state[attn.o.weight]["momentum_buffer"] = torch.ones_like(weight)
    ckpt = dict(state_dict={"model."+k: v for k, v in net.state_dict().items()},
                optimizer_states=[old.muon.state_dict(), old.adamw.state_dict()])
    with patch.object(model, "ATTN_GATE_START", "graft"):
        attn.add_gate()
    fresh, _, _ = train.optimizers(net)
    opts = [fresh.muon, fresh.adamw]
    assert graft(ckpt, net, opts, "graft")
    assert not graft(ckpt, net, opts, "graft")
    net.load_state_dict({k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()})
    for opt, state in zip(opts, ckpt["optimizer_states"], strict=True):
        opt.load_state_dict(state)
    assert torch.equal(attn.o.weight, weight * 2)
    assert (fresh.muon.state[attn.o.weight]["momentum_buffer"] == .5).all()
    values = torch.ones(1, 2, model.WIDTH)
    assert torch.equal(attn._gate(values, values), values * .5)


def test_3070_combined_tile_study(tmp_path):
    study = Study('3070', str(BASE), sys.executable, 'a' * 40, ['compact-tiles'], ['wide'], kernels=True)
    ctl = study.prepare('wide', 'ctl', tmp_path / 'ctl')
    candidate = study.prepare('wide', 'compact-tiles', tmp_path / 'candidate')
    assert ctl['env']['T64_RAGGED_LAYOUT'] == candidate['env']['T64_RAGGED_LAYOUT'] == 'compact'
    assert 'T64_RAGGED_COMPACT_TILES' not in ctl['env']
    assert candidate['env']['T64_RAGGED_COMPACT_TILES'] == '1'
    assert ctl['run_id'] != candidate['run_id']
    for card, shapes in [('4090', ['wide']), ('3070', ['cur'])]:
        with pytest.raises(ValueError):
            Study(card, str(BASE), sys.executable, 'a' * 40, ['compact-tiles'], shapes)


def test_fused_silu_is_a_single_flag_on_compiled_wide_control(tmp_path):
    study = Study('3070', str(BASE), sys.executable, 'a' * 40, ['fused-silu'], ['wide'])
    ctl = study.prepare('wide', 'ctl', tmp_path / 'ctl')
    candidate = study.prepare('wide', 'fused-silu', tmp_path / 'candidate')
    a, b = ctl['env'], candidate['env']
    assert b == {**a, 'T64_RAGGED_FUSED_SILU': '1'}
    assert a['T64_RAGGED_LAYOUT'] == 'compact'
    assert a['T64_RAGGED_COMPACT_TILES'] == a['T64_COMPILE_VISIT'] == '1'
    assert ctl['seed'] == candidate['seed'] == 73
    assert ctl['run_id'] != candidate['run_id']
    for card, shape in [('4090', 'wide'), ('4090', 'cur'), ('3070', 'cur')]:
        other = Study(card, str(BASE), sys.executable, 'a' * 40, ['fused-silu'], [shape])
        control = other.prepare(shape, 'ctl', tmp_path / (card + shape + 'ctl'))
        trial = other.prepare(shape, 'fused-silu', tmp_path / (card + shape + 'trial'))
        assert trial['env'] == {**control['env'], 'T64_RAGGED_FUSED_SILU': '1'}
        assert 'T64_RAGGED_COMPACT_TILES' not in control['env']
        assert control['env']['T64_COMPILE_VISIT'] == '1'


def test_fused_first_is_only_for_the_fused_pair():
    assert Study('3070', str(BASE), sys.executable, 'a' * 40, ['fused-silu'], ['wide'], fused_first=True).fused_first
    with pytest.raises(ValueError):
        Study('3070', str(BASE), sys.executable, 'a' * 40, ['compact'], ['wide'], fused_first=True)
