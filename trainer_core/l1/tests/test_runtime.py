"""Lifecycle checks for the same trainer boundary used by torchrun."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import signal

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from trainer_core.experiment import worker_args
from trainer_core.l1 import train_dual as engine
from trainer_core.l1.data import TOKENIZER_SHA, digest
from trainer_core.l1.recipe import L1
from trainer_core.l1.runtime import stop_signals
from .test_shared_update import TinyR1, fixture


def _make_job(path: Path, ranks=1, writer="native"):
    data = path / "data"
    data.mkdir()
    packed = np.tile(fixture(40), (1, 1, 16))
    np.save(data / "train.npy", packed, allow_pickle=False)
    meta = {"train": {"sha256": digest(data / "train.npy"), "rows": len(packed)},
            "tokenizer_sha256": TOKENIZER_SHA}
    manifest = data / "manifest.json"
    manifest.write_text(json.dumps(meta))
    return L1(data, digest(manifest), path / "full", steps=4, ranks=ranks, device="cpu",
              backend="ddp" if ranks > 1 else "torch", global_rows=8, micro=2,
              checkpoint_every=2, writer=writer)


def _load(args):
    return torch.load(args.run / "latest.pt", weights_only=True, map_location="cpu")


def _roundtrip(args, rank):
    engine.R1 = TinyR1
    device = torch.device("cpu")
    assert engine.parse_args(worker_args(args)) == args
    engine.run(args, rank, device)
    short = replace(args, run=args.run.parent / "split", steps=3)
    engine.run(short, rank, device)
    assert _load(short)["progress"][:2] == (24, 3)
    engine.run(replace(short, resume=True, steps=4), rank, device)
    full, restored = _load(args), _load(short)
    assert full.keys() == restored.keys()
    for name in full:
        if name in ("identity", "next_batch"):
            assert full[name] == restored[name]
        else:
            torch.testing.assert_close(full[name], restored[name], rtol=0, atol=0)
    assert len(restored["rank_rng"]) == args.ranks
    assert restored["progress"][:2] == (32, 4)
    data = np.load(args.data / "train.npy", allow_pickle=False)
    assert restored["next_batch"] == hashlib.sha256(data[32:40].tobytes()).hexdigest()


def _ddp(rank, url, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        _roundtrip(args, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="PyTorch built without Gloo")
def test_two_ranks_exact_resume(tmp_path):
    args = _make_job(tmp_path, 2)
    mp.spawn(_ddp, args=((tmp_path / "group").as_uri(), args), nprocs=2, join=True)


@pytest.mark.parametrize("writer", ["sync", "native"])
def test_local_exact_resume_rejects_drift(tmp_path, writer, monkeypatch):
    monkeypatch.setattr(engine, "R1", TinyR1)
    args = _make_job(tmp_path, writer=writer)
    _roundtrip(args, 0)
    resume = replace(args, resume=True, steps=5)
    for bad in [dict(micro=1), dict(global_rows=4), dict(seed=82), dict(qat="w4"),
                dict(refinement=64), dict(checkpoint_every=10)]:
        with pytest.raises(ValueError, match="identity"):
            engine.run(replace(resume, **bad), 0, torch.device("cpu"))
    bad = _load(resume)
    bad["next_batch"] = "bad"
    torch.save(bad, args.run / "latest.pt")
    with pytest.raises(ValueError, match="next batch"):
        engine.run(resume, 0, torch.device("cpu"))
    with pytest.raises(ValueError, match="launch pin"):
        engine.run(replace(resume, manifest_sha256="a" * 64), 0, torch.device("cpu"))
    with (args.data / "train.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="data differs"):
        engine.run(resume, 0, torch.device("cpu"))


def test_safe_signal_and_drain(tmp_path, monkeypatch):
    args = _make_job(tmp_path)
    original = signal.getsignal(signal.SIGTERM)
    with stop_signals() as test:
        assert not test()
    assert signal.getsignal(signal.SIGTERM) == original
    monkeypatch.setattr(engine, "R1", TinyR1)
    events = []

    def handle(event, **fields):
        events.append((event, fields))
        if event == "update" and fields["step"] == 3:
            signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(engine, "emit", handle)
    engine.run(args, 0, torch.device("cpu"))
    assert signal.getsignal(signal.SIGTERM) == original
    name, last = events[-1]
    assert name == "finished" and last["stopped"]
    assert last["step"] == last["durable_step"] == _load(args)["progress"][1] == 3
    assert last["drained_targets_per_second"] > 0


def test_cpu_profiler_is_optional_and_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "R1", TinyR1)
    args = replace(_make_job(tmp_path), trace_wait=0, trace_steps=1)
    engine.run(args, 0, torch.device("cpu"))
    assert len(list(args.run.glob("profile-rank0-*.json.gz"))) == 1
    ops, = args.run.glob("profile-rank0-*-ops.json")
    assert any(row["op"] == "aten::linear" for row in json.loads(ops.read_bytes()))

