"""Exercise real Gloo collectives with the same optimization contract as R1."""
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from trainer_core.l1.distributed import make_reducer, ranked_step
from trainer_core.l1.train import optimizers, train_step


class TinyR1(nn.Module):
    """Different geometry, real sparse gradients and nontrivial route counts."""

    def __init__(self, *_, **__):
        super().__init__()
        self.embedding = nn.Embedding(11, 4)
        self.engram = nn.Module()
        self.engram.rows = nn.Embedding(11, 4, sparse=True)
        self.classifier = nn.Linear(4, 11)
        self.register_buffer("route_ema", torch.zeros(2, 3))

    def forward(self, ids, segment, pos):
        logits = self.classifier(self.embedding(ids) + self.engram.rows(ids))
        valid = ids[segment >= 0]
        load = torch.bincount(valid % 3, minlength=3)
        return logits, torch.stack((load, load.roll(1))) * 2

    @torch.no_grad()
    def balance(self, load):
        self.route_ema.add_(load)


def fixture(n=8):
    rng = np.random.default_rng(42)
    rows = rng.integers(0, 11, (n, 5, 8), dtype=np.int32)
    rows[:, 2] = 0
    rows[:, 3] = np.arange(8)
    rows[:, 4] = 1
    rows[1, 4, 2:] = 0
    # Duplicate sparse rows both within and across ranks.
    rows[::2, 0] = 2
    return rows


def make():
    torch.manual_seed(91)
    model = TinyR1()
    return (model, *optimizers(model))


def _compare(local, shared):
    for a, b in zip(local[:3], shared[:3]):
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=2e-5, atol=2e-7)


def _worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2,
                            timeout=timedelta(seconds=50))
    try:
        device = torch.device("cpu")
        local = make()
        shared = make()
        reducer = make_reducer(shared[0], shared[3])
        for i, condition in enumerate(("one", "accum", "empty_rank", "empty_chunk", "accum"), 1):
            batch = fixture(4 if condition == "one" else 8)
            if condition.startswith("empty"):
                batch[2:4, 4] = 0
            if condition == "empty_rank":
                batch[6:8, 4] = 0
            oracle = train_step(*local, batch, 2, i, device)
            before = reducer.sum_calls[0]
            actual = ranked_step(*shared, batch, 2, i, device, rank, 2, reducer)
            assert actual["valid_targets"] == int(batch[:, 4].sum())
            assert actual["loss"] == pytest.approx(oracle["loss"], abs=1e-6)
            assert actual["grad_norm"] == pytest.approx(oracle["grad_norm"], abs=2e-6)
            assert actual["routed_slots_by_site"] == oracle["routed_slots_by_site"]
            # One tiny bucket per full update, independent of accumulation.
            assert reducer.sum_calls[0] - before == int(not condition.startswith("empty"))
            _compare(local, shared)
        batch[:, 4] = 0
        assert ranked_step(*shared, batch, 2, 6, device, rank, 2, reducer) is None
        _compare(local, shared)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="PyTorch built without Gloo")
def test_gloo_matches_local_for_accumulation_ragged_and_empty(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=2, join=True)


def test_local_handles_a_short_last_chunk_and_checks_geometry():
    local = make()
    rows = fixture(7)
    device = torch.device("cpu")
    metrics = train_step(*local, rows, 3, 1, device)
    assert metrics["valid_targets"] == 50
    assert metrics["routed_slots_by_site"] == [112, 112]
    for micro, rank, world in ((0, 0, 1), (1, 2, 2), (2, 0, 2)):
        with pytest.raises(ValueError):
            ranked_step(*local, rows, micro, 2, device, rank, world)

