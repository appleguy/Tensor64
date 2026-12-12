from __future__ import annotations

import pytest
import torch

from trainer_core import config as C
from trainer_core import registry as R
from trainer_core.tests._tiny import write_mix
from trainer_core.train import Engine


@pytest.mark.parametrize("model_name", ["smoke512", "smoke640"])
def test_dry_run_trains_and_resumes_at_both_widths(tmp_path, model_name):
    """The brief's dry run: a tiny model at d_model 512 and 640, train+resume."""
    res = C.Resolved(C.load_model(model_name), C.load_profile("cpu"))
    assert res.arch["d_model"] in (512, 640)
    mix_path = write_mix(tmp_path / "data", tokens=200_000, vocab=res.vocab, name="s0")
    mix = __import__("json").loads(mix_path.read_text())
    plan = R.resolve_plan(res)
    a = Engine(res, plan, mix, seed=0)
    la = a.train_step(0, 4)["loss"]
    a.save(str(tmp_path / "out"), 3)
    b = Engine(res, plan, mix, seed=0)
    assert b.load(str(tmp_path / "out"), resume=True) == 3
    lb = b.train_step(3, 4)["loss"]
    a2 = Engine(res, plan, mix, seed=0)
    a2.load(str(tmp_path / "out"), resume=True)
    lb2 = a2.train_step(3, 4)["loss"]
    assert torch.isfinite(torch.tensor([la, lb, lb2])).all()
    assert abs(lb - lb2) < 1e-4
