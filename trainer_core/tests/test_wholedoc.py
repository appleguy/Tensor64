from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from trainer_core import registry as R
from trainer_core.sampler import WholeDocMix
from trainer_core.tests._tiny import tiny_res, write_mix
from trainer_core.train import Engine


def write_docs(path, lens):
    out = []
    for i, ln in enumerate(lens):
        out += [1 + i] * int(ln) + [0]
    np.array(out, np.uint16).tofile(path)
    return path


def test_whole_documents_are_trained_exactly_once(tmp_path):
    """Every document's tokens are predicted once, in order; a document that
    fits in a row is never cut."""
    rng = np.random.default_rng(0)
    lens = rng.choice([1, 5, 60, 64, 65, 66, 129, 200], 400)
    path = write_docs(tmp_path / "a.bin", lens)
    loader = WholeDocMix([dict(name="a", path=str(path), weight=1.0)], 64, 4,
                         cache_dir=str(tmp_path), pin=False)
    seen = np.zeros(len(lens) + 1, int)
    cut = 0
    for _ in range(60):
        x, y = loader.next_batch()
        for a, b in zip(x.numpy(), y.numpy()):
            good = b > 0
            np.add.at(seen, b[good], 1)
            v = a[: np.flatnonzero(b != -100)[-1] + 1]
            for d in np.unique(v[v > 0]):
                if lens[d - 1] + 1 <= 65 and (v == d).sum() != lens[d - 1]:
                    cut += 1
    assert cut == 0
    assert (seen[1:] <= lens).all(), (seen[1:] - lens)[:10]  # never twice
    assert (seen[1:] > 0).sum() > 100  # and the batches did read documents


def test_resume_restores_pending_pool_and_long_tail(tmp_path):
    """The audit fixtures: a split long document and a best-fit pool must resume
    on exactly the same next rows."""
    rng = np.random.default_rng(1)
    lens = [300] + list(rng.choice([3, 7, 20, 40], 120))  # first doc spans several rows
    path = write_docs(tmp_path / "docs.bin", lens)
    mix = [dict(name="d", path=str(path), weight=1.0)]
    a = WholeDocMix(mix, 64, 3, cache_dir=str(tmp_path), pin=False)
    for _ in range(6):
        a.next_batch()
    st = json.loads(json.dumps(a.state()))  # must survive a checkpoint round-trip
    b = WholeDocMix(mix, 64, 3, cache_dir=str(tmp_path), pin=False)
    b.load_state(st)
    assert a.pos == b.pos
    for _ in range(6):
        xa, ya = a.next_batch()
        xb, yb = b.next_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_from_tokens_does_not_skip_a_document_at_its_start(tmp_path):
    """The audit case: offsets 0, 3, 6 with three-token documents (two data
    tokens plus EOS), so each start is exactly 3."""
    path = write_docs(tmp_path / "three.bin", [2] * 8)
    loader = WholeDocMix([dict(name="t", path=str(path), weight=1.0)], 16, 2,
                         cache_dir=str(tmp_path), pin=False)
    for offset, want in ((0, 0), (3, 1), (6, 2)):
        loader.from_tokens([offset])
        assert loader.pos == [want], (offset, loader.pos)
    loader.from_tokens([2])   # two tokens read: doc 0's EOS is still unread
    assert loader.pos == [0]
    loader.from_tokens([1])   # inside doc 0
    assert loader.pos == [0]


def test_corpus_change_fails_closed(tmp_path):
    path = tmp_path / "c.bin"
    write_docs(path, [4, 5, 6, 7])
    mix = [dict(name="c", path=str(path), weight=1.0)]
    a = WholeDocMix(mix, 16, 2, cache_dir=str(tmp_path), pin=False)
    st = a.state()
    with open(path, "ab") as f:
        f.write(np.array([0, 0], np.uint16).tobytes())
    b = WholeDocMix(mix, 16, 2, cache_dir=str(tmp_path), pin=False)
    with pytest.raises(ValueError, match="fingerprint"):
        b.load_state(st)


def test_engine_wholedoc_resume_matches_next_batches(tmp_path):
    res = tiny_res()
    res.recipe["sampler"] = "wholedoc"
    mix_path = write_mix(tmp_path / "data", tokens=200_000, vocab=128)
    mix = json.loads(mix_path.read_text())
    plan = R.resolve_plan(res)
    a = Engine(res, plan, mix, seed=0)
    for _ in range(2):
        a.train_step(0, 4)  # advances 2*accum sampler rows
    a.save(str(tmp_path / "out"), 2)
    b = Engine(res, plan, mix, seed=0)
    assert b.load(str(tmp_path / "out"), resume=True) == 2
    assert b.resume_kind == "new"
    for _ in range(3):
        xa, ya = a.loader.next_batch()
        xb, yb = b.loader.next_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_legacy_checkpoint_token_offsets_map_to_document_ordinals(tmp_path):
    """A legacy checkpoint records contiguous-loader token offsets. Resuming it
    under the whole-document sampler must name the first document not completely
    behind that offset, not treat the offset as a document number."""
    mix = json.loads(write_mix(tmp_path / "data", tokens=200_000, vocab=128).read_text())
    res = tiny_res()
    res.recipe["sampler"] = "mix"
    a = Engine(res, R.resolve_plan(res), mix, seed=0)
    a.loader.next_batch()  # reads bsz * ctx tokens from the contiguous loader
    offset = a.loader.pos[0]
    a.save(str(tmp_path / "out"), 2)

    p = tmp_path / "out" / "latest.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    del ck["format"], ck["data_rng"]
    torch.save(ck, p)

    res.recipe["sampler"] = "wholedoc"
    b = Engine(res, R.resolve_plan(res), mix, seed=0)
    assert b.load(str(tmp_path / "out"), resume=True) == 2
    assert b.resume_kind == "legacy"

    fresh = WholeDocMix(mix, res.ctx, res.microbatch, 0, pin=False)
    fresh.from_tokens([offset])
    assert b.loader.pos == fresh.pos
