from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from trainer_core import registry as R
from trainer_core.tests._tiny import tiny_res
from trainer_core.train import FORMAT, Engine


def write_multi(tmp_path, weights=(0.7, 0.3)):
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    mix = []
    for i, w in enumerate(weights):
        p = d / f"src{i}.bin"
        rng.integers(0, 128, size=300_000, dtype=np.uint16).tofile(p)
        mix.append({"name": f"src{i}", "path": str(p), "weight": w})
    return mix


def engine(tmp_path, mix, kind="mix", seed=0):
    res = tiny_res()
    res.recipe["sampler"] = kind
    return Engine(res, R.resolve_plan(res), mix, seed=seed)


@pytest.mark.parametrize("kind", ["mix", "shuffle", "wholedoc"])
def test_exact_multisource_next_batch_across_resume(tmp_path, kind):
    """A resumed run must read exactly the bytes the saved run would read next."""
    mix = write_multi(tmp_path)
    a = engine(tmp_path, mix, kind)
    for _ in range(3):  # advance the stream and the active source counters
        a.loader.next_batch()
    a.save(str(tmp_path / "out"), 2)

    b = engine(tmp_path, mix, kind)
    assert b.load(str(tmp_path / "out"), resume=True) == 2
    assert b.resume_kind == "new"
    for _ in range(3):
        xa, ya = a.loader.next_batch()
        xb, yb = b.loader.next_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    assert a.loader.pos == b.loader.pos


def _saved(tmp_path, kind="mix"):
    mix = write_multi(tmp_path)
    a = engine(tmp_path, mix, kind)
    a.save(str(tmp_path / "out"), 2)
    return mix


def test_missing_engram_adam_fails_closed(tmp_path):
    mix = _saved(tmp_path)
    (tmp_path / "out" / "engram-adam.pt").unlink()
    with pytest.raises(ValueError, match="missing engram-adam.pt"):
        engine(tmp_path, mix).load(str(tmp_path / "out"))


def test_mixed_generation_fails_closed(tmp_path):
    mix = _saved(tmp_path)
    p = tmp_path / "out" / "engram.pt"
    obj = torch.load(p, map_location="cpu", weights_only=False)
    torch.save(dict(obj, step=3), p)
    with pytest.raises(ValueError, match="mixed checkpoint generation"):
        engine(tmp_path, mix).load(str(tmp_path / "out"))


def test_sampler_identity_mismatch_fails_closed(tmp_path):
    mix = _saved(tmp_path)
    p = tmp_path / "out" / "latest.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    ck["sampler"]["identity"] = "0000000000000000"
    torch.save(ck, p)
    with pytest.raises(ValueError, match="sampler identity mismatch"):
        engine(tmp_path, mix).load(str(tmp_path / "out"))


def test_missing_data_pos_fails_closed(tmp_path):
    mix = _saved(tmp_path)
    p = tmp_path / "out" / "latest.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    del ck["data_pos"]
    torch.save(ck, p)
    with pytest.raises(ValueError, match="data_pos"):
        engine(tmp_path, mix).load(str(tmp_path / "out"))


def test_missing_sampler_state_fails_closed_for_wholedoc(tmp_path):
    mix = _saved(tmp_path, "wholedoc")
    p = tmp_path / "out" / "latest.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    del ck["data_rng"]
    torch.save(ck, p)
    with pytest.raises(ValueError, match="sampler RNG state"):
        engine(tmp_path, mix, "wholedoc").load(str(tmp_path / "out"))


def test_missing_sampler_rng_fails_closed_for_mix(tmp_path):
    mix = _saved(tmp_path)
    p = tmp_path / "out" / "latest.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    del ck["data_rng"]
    torch.save(ck, p)
    with pytest.raises(ValueError, match="sampler RNG state"):
        engine(tmp_path, mix).load(str(tmp_path / "out"))


def test_shuffle_needs_no_rng_state(tmp_path):
    mix = _saved(tmp_path, "shuffle")
    p = tmp_path / "out" / "latest.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert "data_rng" not in ck  # the shuffle sampler is a function of pos+seed
    engine(tmp_path, mix, "shuffle").load(str(tmp_path / "out"))


def test_missing_engram_weights_fails_closed(tmp_path):
    mix = _saved(tmp_path)
    (tmp_path / "out" / "engram.pt").unlink()
    with pytest.raises(ValueError, match="missing engram.pt"):
        engine(tmp_path, mix).load(str(tmp_path / "out"))
