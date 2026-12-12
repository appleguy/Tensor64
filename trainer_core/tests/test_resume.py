from __future__ import annotations

import json

import torch

from trainer_core import registry as R
from trainer_core.model import dense_state
from trainer_core.tests._tiny import tiny_res, write_mix
from trainer_core.train import Engine


def _engine(tmp_path, seed=0):
    res = tiny_res()
    mix = json.loads((tmp_path / "data" / "mix.json").read_text())
    return res, Engine(res, R.resolve_plan(res), mix, seed=seed)


def test_resume_continues_the_run(tmp_path):
    write_mix(tmp_path / "data", tokens=200_000, vocab=128)
    res, a = _engine(tmp_path)
    a.train_step(0, 4)
    a.train_step(1, 4)
    a.save(str(tmp_path / "out"), 2)

    _, b = _engine(tmp_path)
    assert b.load(str(tmp_path / "out"), resume=True) == 2
    assert b.uses_muon is True
    assert b.loader.pos == a.loader.pos
    assert b.table_adam.step_n == a.table_adam.step_n == 2

    la = [a.train_step(i, 4)["loss"] for i in (2, 3)]
    lb = [b.train_step(i, 4)["loss"] for i in (2, 3)]
    for x, y in zip(la, lb):
        assert abs(x - y) < 1e-3, (x, y)

    # Tables are saved as fp16 (legacy contract), so a resumed run sees rows
    # quantised to one fp16 ULP; Muon's bf16 Newton-Schulz can then round its
    # update one bf16 ULP differently. Loss must still match; params match to
    # that noise, not bit-for-bit.
    sa, sb = dense_state(a.raw), dense_state(b.raw)
    for k in sa:
        torch.testing.assert_close(sa[k], sb[k], rtol=1e-2, atol=1e-3, msg=k)
    for ta, tb in zip(a.raw.engram.tables, b.raw.engram.tables):
        torch.testing.assert_close(ta.detach(), tb.detach(), rtol=2e-3, atol=2e-3)


def test_legacy_adamw_checkpoint_loads(tmp_path):
    """A canonical-script checkpoint has no `muon` state; it must still resume."""
    write_mix(tmp_path / "data", tokens=200_000, vocab=128)
    res, a = _engine(tmp_path)
    a.train_step(0, 4)
    a.train_step(1, 4)
    out = tmp_path / "legacy"
    out.mkdir()
    named = [p for n, p in a.raw.named_parameters() if not n.startswith("engram.tables.")]
    opt = torch.optim.AdamW(named, lr=3e-4, weight_decay=0.1)
    torch.save(dict(model=dense_state(a.raw), opt=opt.state_dict(), step=2,
                    data_pos={"s0": 128}), out / "latest.pt")
    torch.save(dict(tables=[t.detach().half() for t in a.raw.engram.tables]),
               out / "engram.pt")

    _, b = _engine(tmp_path)
    assert b.load(str(out), resume=True) == 2
    assert b.uses_muon is False, "legacy AdamW checkpoint must switch the optimizer"
    assert b.loader.pos == [128]
    st = b.train_step(2, 4)
    assert st["loss"] == st["loss"]  # finite
