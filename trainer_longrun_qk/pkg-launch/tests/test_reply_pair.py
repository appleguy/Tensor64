"""Invented rows for the S1 prompt-loss comparison. No parent or corpus access."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from training import fit, mlflow_hook, reply
from training.chat_data import ANSWER, QUESTION, mask_row
from training.identity import atomic_json, check_arm, run_id_of, sha256_file

PACKAGE = Path(__file__).resolve().parents[1]


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(81).reshape(9, 9).float())
        self.engram = SimpleNamespace(rows=torch.nn.Embedding(2, 2))
        self.route_ema = torch.empty(0, 0)
        self.calls = 0

    def forward(self, x, seg, pos):
        self.calls += 1
        return self.table[x] * .01, self.route_ema.long()

    def balance(self, loads):
        pass


def test_selection_loss_matches_two_class_ce_on_one_decision_per_reply(monkeypatch):
    monkeypatch.syspath_prepend(str(PACKAGE.parent / "work/trainer_core"))
    from l1.distributed import ranked_step
    model = Toy()
    optimizer = torch.optim.SGD([model.table], lr=0.)
    batch = np.zeros((2, 6, 5), np.int16)
    x, y, seg, pos, mask, foil = batch.transpose(1, 0, 2)
    x[:] = [[1, 2, 3, 4, 5], [2, 3, 6, 5, 0]]
    y[:, :-1] = x[:, 1:]
    seg[1, -1] = -1
    mask[0, 1:] = 1
    mask[1, :4] = 1
    foil[0, 2], foil[1, 1] = 6, 4
    ref = model.table.detach().clone().requires_grad_()
    logits = ref[torch.tensor(x).long()] * .01
    ce = F.cross_entropy(logits.flatten(0, 1), torch.tensor(y).long().flatten(), reduction="none")
    reply = ce[torch.tensor(mask).bool().flatten()].mean()
    choices = logits[[0, 1], [2, 1]][:, [4, 6]]
    loss = reply + F.cross_entropy(choices, torch.tensor([0, 1]), reduction="sum") / 8
    loss.backward()
    def run():
        return ranked_step(model, optimizer, None, [model.table], batch, 1, 1,
                           torch.device("cpu"), 0, 1, lr=0., prompt_weight=0)
    metrics = run()
    assert metrics["loss"] == pytest.approx(loss.item())
    assert metrics["reply_ce"] == pytest.approx(reply.item())
    assert metrics["valid_targets"] == 8
    torch.testing.assert_close(model.table.grad, ref.grad, atol=1e-8, rtol=1e-5)
    foil[0, 0] = 2
    with pytest.raises(ValueError, match="competing key"):
        run()


def test_prompt_only_chunk_and_uneven_replies(monkeypatch):
    monkeypatch.syspath_prepend(str(PACKAGE.parent / "work/trainer_core"))
    from l1.distributed import ranked_step
    rows = np.zeros((64, 5, 5), np.int16)
    x, y, seg, pos, mask = rows.transpose(1, 0, 2)
    seg.fill(-1)
    x[:59, :4] = [1, 2, 3, 4]
    y[:59, :4] = [2, 3, 4, 0]
    seg[:59, :4] = 0
    pos[:59, :4] = np.arange(4)
    # The first chunk has only prompt targets. Model a non-EOS continuation.
    y[:16, 3] = 5
    mask[16:32, 3] = 1
    mask[32:48, 1:4] = 1
    mask[48:59, 2:4] = 1
    live, replies = torch.tensor(seg >= 0), torch.tensor(mask > 0)
    assert replies.sum() == 86
    grad = {}
    for coefficient in (None, 0, 1):
        model = Toy()
        optimizer = torch.optim.SGD([model.table], lr=0.)
        ref = model.table.detach().clone().requires_grad_()
        ce = F.cross_entropy((ref[torch.tensor(x).long()] * .01).flatten(0, 1),
                             torch.tensor(y).long().flatten(), reduction="none").reshape(x.shape)
        objective = ce[live if coefficient else replies].sum() / replies.sum()
        objective.backward()
        kwargs = {} if coefficient is None else {"prompt_weight": coefficient}
        result = ranked_step(model, optimizer, None, [model.table], rows, 16, 1,
                             torch.device("cpu"), 0, 1, lr=0., **kwargs)
        assert result["grad_norm"] < 1
        assert result["loss"] == pytest.approx(objective.item())
        assert model.calls == (4 if coefficient else 3)
        torch.testing.assert_close(model.table.grad, ref.grad, atol=1e-8, rtol=1e-5)
        grad[coefficient] = model.table.grad
        assert result["valid_targets"] == (236 if coefficient else 86)
        if coefficient is None:
            assert "reply_ce" not in result
        else:
            assert result["reply_ce"] == pytest.approx(ce[replies].mean().item())
            assert (result["reply_targets"], result["prompt_targets"]) == (86, 150)
    assert torch.equal(grad[None], grad[0])
    assert not grad[0][1].any() and grad[1][1].any()
    assert not grad[1][0].any()
    mask.fill(0)
    args = model, optimizer, None, [model.table], rows, 16, 1, torch.device("cpu"), 0
    assert ranked_step(*args, 1, prompt_weight=1) is None
    with pytest.raises(ValueError, match="one rank"):
        ranked_step(*args, 2, prompt_weight=1)


@pytest.fixture
def study(tmp_path):
    data = tmp_path / "qa"
    data.mkdir()
    rows = np.zeros((59, 5, 512), np.int16)
    for i, row in enumerate(rows):
        x, y, seg, pos, _ = row
        tokens = QUESTION + [13] + ANSWER + [14] * (i % 3 + 1)
        x[:len(tokens)] = tokens
        y[:-1] = x[1:]
        seg[len(tokens):] = -1
        pos[:len(tokens)] = np.arange(len(tokens))
        mask_row(row, statement=False)
    np.save(data / "planes.npy", rows)
    stats = dict(documents=59, turns=59, rows=59, selected_ids_sha256="abc", prompt_kept=0,
                 supervised_targets=int(rows[:, 4].sum()), prompt_targets=59 * 10)
    atomic_json(data / "splice.json", dict(overlay_sha256=sha256_file(data / "planes.npy")))
    atomic_json(data / "overlay.json", dict(sources=dict(qa=dict(whole=stats)),
                                          splice_sha256=sha256_file(data / "splice.json")))
    parent = tmp_path / "parent"
    arm = parent / "arm"
    arm.mkdir(parents=True)
    graph = arm / "model.keras.json"
    graph.symlink_to(PACKAGE / "inputs/ctrl/model.keras.json")
    cfg = dict(arm="ctrl", graph_id="test", graph_sha=sha256_file(graph), seed=73, commit="test",
               data_sha="test", model=dict(commit="tiny", tag="toy"), env=dict(T64_DENSE_ARCH="s1"),
               execution=dict(world=1), optimizer=dict(name="muon"),
               data=dict(global_rows=64, micro_rows=16, context=512))
    cfg["run_id"] = run_id_of(cfg)
    atomic_json(arm / "resolved.json", cfg)
    export = parent / "run/train32768/export/model.pt"
    export.parent.mkdir(parents=True)
    torch.save(dict(model=Toy().state_dict(), progress=[0, 32768, 0, 0], run_id=cfg["run_id"]), export)
    digest = sha256_file(export)
    atomic_json(export.parents[1] / "receipt.json", dict(run_id=cfg["run_id"], step=32768,
                binding_sha=check_arm(arm)["binding_sha"], export_sha256=digest))
    return reply.Study(str(parent), digest, "original", str(data), sha256_file(data / "overlay.json"),
                       0, "primary", "score", "alternate", updates=1)


def test_standalone_one_pass_and_identity(study, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    chat, steps = reply.prepare(study, first)
    other, other_steps = reply.prepare(replace(study, prompt_weight=1), second)
    assert steps == other_steps == 1
    assert chat.run_id != other.run_id and chat.facts == other.facts
    assert np.array_equal(chat.rows, other.rows)
    assert np.array_equal(chat.rows[:59], np.load(Path(study.pack) / "planes.npy"))
    assert (chat.rows[59:, 2] == -1).all() and not chat.rows[59:, [0, 1, 3, 4]].any()
    assert chat.facts["pad"] == 5 and chat.facts["eos_targets"] == 59
    assert (chat.rows[:, 4].astype(bool) & (chat.rows[:, 1] == 0)).sum() == 59
    assert reply.run(study, first, None, prepare_only=True)["run_id"] == chat.run_id
    model = Toy()
    model.table.detach().zero_()
    chat.initialize(model)
    torch.testing.assert_close(model.table, Toy().table)
    with pytest.raises(RuntimeError):
        other.initialize(torch.nn.Linear(1, 1))
    arm = check_arm(first / "arm")
    cfg = arm["resolved"]
    assert cfg["optimizer"] == check_arm(second / "arm")["resolved"]["optimizer"]
    assert fit.learning_schedule(None, cfg)["kind"] == "constant"
    client = Mock()
    mlflow_hook._identity(client, "child", SimpleNamespace(data=study.pack), arm, cfg, None)
    client.set_tag.assert_any_call("child", "tensor64.parent_kind", "weights-only")
    client.set_tag.assert_any_call("child", "tensor64.parent_export_sha256", study.parent_export_sha256)
    item, = client.log_inputs.call_args.kwargs["datasets"]
    assert json.loads(item.dataset.source)["uri"] == str(Path(study.pack) / "overlay.json")
    with pytest.raises(ValueError, match="run_id"):
        reply.prepare(replace(study, prompt_weight=1), first)
    with pytest.raises(ValueError, match="parent"):
        reply.prepare(replace(study, parent_export_sha256="wrong"), first)
    with pytest.raises(ValueError, match="weight"):
        reply.prepare(replace(study, prompt_weight=True), first)
    with pytest.raises(ValueError, match="complete"):
        reply.prepare(replace(study, updates=2), first)
    (Path(study.pack) / "planes.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="planes"):
        reply.prepare(study, first)


def test_native_reply_fit_to_receipt(study, tmp_path, monkeypatch):
    """One CPU update through Lightning, the real loss and optimizers, and offline MLflow."""
    from n1stack.manifest import REPLY_DISTRIBUTED
    monkeypatch.setenv("T64_MLFLOW_OFFLINE", "1")
    monkeypatch.syspath_prepend(str(PACKAGE.parent / "work/trainer_core"))
    from l1 import train, distributed

    class Tiny(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.embedding = torch.nn.Embedding(9, 4)
            self.engram = torch.nn.Module()
            self.engram.rows = torch.nn.Embedding(9, 4, sparse=True)
            self.out = torch.nn.Linear(4, 9, bias=False)
            self.route_ema = torch.empty(0, 0)

        def forward(self, x, seg, pos):
            return self.out(self.embedding(x) + self.engram.rows(x)), self.route_ema.long()

        def balance(self, loads):
            pass

    def optimizers(model):
        dense = train.MuonAdamW(train.Muon([model.out.weight]), torch.optim.AdamW(model.embedding.parameters()))
        return dense, train.RowAdam(model.engram.rows.weight), [model.out.weight, model.embedding.weight]

    # Map the made-up dialogue to the fixture's nine-token vocabulary.
    root = tmp_path / "run"
    chat, _ = reply.prepare(replace(study, prompt_weight=1), root)
    xy = chat.rows[:, :2]
    xy[xy != 0] = xy[xy != 0] % 8 + 1
    parent = Tiny()
    monkeypatch.setattr(chat, "initialize", lambda model: model.load_state_dict(parent.state_dict()))
    lib = SimpleNamespace(distributed=distributed, pins={"distributed.py": REPLY_DISTRIBUTED},
                          model=SimpleNamespace(R1=Tiny, TOPK=0, DENSE_ARCH="s1"),
                          train=SimpleNamespace(optimizers=optimizers),
                          schedule=SimpleNamespace(learning_rate=lambda cfg, step: cfg["lr"]))
    monkeypatch.setattr(fit, "load_trainer", lambda *args, **kwargs: lib)
    monkeypatch.setattr(distributed.RF, "ENGRAM_LR", 1.)
    output = root / "run/train1"
    args = fit.parser().parse_args(["--arm-dir", str(root / "arm"), "--output", str(output),
                                    "--l1", str(tmp_path), "--data", study.pack, "--accelerator", "cpu"])
    receipt = fit.run(args, chat=chat)
    trace = json.loads((output / "steps.jsonl").read_text())
    assert receipt["progress"] == [64, 1, 766, 766]
    assert trace["reply_targets"] == 176 and trace["prompt_targets"] == 590
    assert receipt["reply"]["reply_ce"] == trace["reply_ce"] < trace["loss"]
    assert receipt["reply"]["prompt_weight"] == 1
    assert receipt["engine"] == "native" and receipt["restart"] is None
    assert sha256_file(output / "export/model.pt") == receipt["export_sha256"]
    assert not (output / mlflow_hook.MARKER).exists()
    from mlflow.tracking import MlflowClient
    saved = MlflowClient(mlflow_hook.uri_for(output)).get_run(receipt["mlflow_run_id"])
    assert saved.data.metrics["pass_reply_ce"] == trace["reply_ce"]
    assert saved.data.tags["tensor64.tracking"] == "complete"
    assert saved.data.params["reply.prompt_weight"] == "1"
