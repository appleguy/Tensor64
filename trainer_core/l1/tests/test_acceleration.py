"""Execution contract of the optional dual trainer. CPU tests need no Triton install."""

from collections import OrderedDict
from threading import Event

import pytest
import torch
from torch import nn

from trainer_core.l1.distributed import DenseForward, sum_hook
from trainer_core.l1.pinned import PinnedSingleFlight, durable_path
from trainer_core.l1.train_dual import execution


def test_pinned_isolates_live_state_and_metadata(tmp_path):
    ready, proceed = Event(), Event()

    def delayed(root, state):
        ready.set()
        assert proceed.wait(10)
        return durable_path(root, state)

    writer = PinnedSingleFlight(tmp_path, delayed)
    source = nn.Linear(7, 4).state_dict()
    source["weight"].fill_(0.5)
    source._metadata[""]["version"] = 8
    state = {
        "progress": (256, 1, 256, 221),
        "model": source,
        "rng": [torch.get_rng_state()],
    }
    try:
        writer.submit(state)
        assert ready.wait(10)
        assert writer.check() is None
        source["weight"].zero_()
        source._metadata[""]["version"] = 5
        state["rng"][0].zero_()
        state["progress"] = (512, 2, 512, 442)
    finally:
        proceed.set()
        committed = writer.close()
    assert committed == (256, 1, 256, 221)
    saved = torch.load(
        tmp_path / "latest.pt", weights_only=True, map_location="cpu", mmap=True
    )
    assert saved["progress"] == committed
    assert type(saved["model"]) is OrderedDict
    assert saved["model"]["weight"].eq(0.5).all()
    assert saved["model"]._metadata[""]["version"] == 8
    assert saved["rng"][0].any()
    assert [m["step"] for m in writer.metrics] == [1]


def test_pinned_preserves_last_commit_on_failure(tmp_path, monkeypatch):
    writer = PinnedSingleFlight(tmp_path)
    writer.submit({"progress": (256, 1), "leaf": torch.ones(2)})
    assert writer.check(wait=True) == (256, 1)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    writer.submit({"progress": (512, 2), "leaf": torch.zeros(2)})
    with pytest.raises(OSError, match="disk full"):
        writer.close()
    assert [p.name for p in tmp_path.iterdir()] == ["latest.pt"]
    old = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert old["progress"] == (256, 1)
    assert old["leaf"].eq(1).all()


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.engram = nn.Module()
        self.engram.rows = nn.Embedding(7, 3, sparse=True)
        self.dense = nn.Linear(3, 2)

    def forward(self, ids):
        return self.dense(self.engram.rows(ids))


def test_ddp_excludes_sparse_table_but_preserves_gradients():
    model = Small()
    params = list(model.dense.parameters())
    names = tuple(model.state_dict())
    view = DenseForward(model, params)
    assert [id(p) for p in view.parameters()] == list(map(id, params))
    assert tuple(model.state_dict()) == names
    view(torch.tensor([1, 2, 1])).sum().backward()
    assert model.engram.rows.weight.grad.is_sparse
    assert all(p.grad is not None for p in params)
    for wrong in [params[:-1], params + [params[0]], list(model.parameters())]:
        with pytest.raises(ValueError, match="ownership"):
            DenseForward(model, wrong)


def test_reducer_sums_already_globally_normalized_gradients(monkeypatch):
    class Bucket:
        def buffer(self):
            return torch.tensor([2.0, -3.0])

    class Work:
        def get_future(self):
            fut = torch.futures.Future()
            fut.set_result([torch.tensor([3.0, -2.0])])
            return fut

    def collective(x, op, async_op):
        assert op == torch.distributed.ReduceOp.SUM and async_op
        assert x.tolist() == [2.0, -3.0]
        return Work()

    monkeypatch.setattr(torch.distributed, "all_reduce", collective)
    state = [0]
    assert sum_hook(state, Bucket()).wait().tolist() == [3.0, -2.0]
    assert state == [1]


def test_trajectory_pins_execution_settings():
    base = execution()
    for kw in [
        dict(backend="ddp"),
        dict(writer="pinned"),
        dict(bucket=48),
        dict(checkpoint_every=128),
        dict(qat="w4", qat_start=12),
        dict(qat="full", qat_start=12),
    ]:
        assert execution(**kw) != base
    for kw in [
        dict(backend="wrong"),
        dict(writer="bad"),
        dict(bucket=0),
        dict(checkpoint_every=-1),
        dict(qat="none", qat_start=1),
        dict(qat="bad"),
    ]:
        with pytest.raises(ValueError):
            execution(**kw)
