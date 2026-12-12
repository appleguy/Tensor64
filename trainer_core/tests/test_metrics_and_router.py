"""Guard compiled C2K routes and deferred device metrics against silent semantic changes."""
from dataclasses import replace
import json

import torch

from trainer_core import registry
from trainer_core.tests._tiny import tiny_res, write_mix
from trainer_core.train import Engine


def build(tmp_path):
    mix = json.loads(write_mix(tmp_path).read_text())
    res = tiny_res()
    return Engine(res, registry.resolve_plan(res), mix, seed=123)


def test_compiled_argument_and_index_have_identical_router_gradients(tmp_path):
    engine = build(tmp_path)
    model = engine.raw
    x = torch.randn(13, model.cfg.d_model, requires_grad=True)
    w = model.routers[0].weight
    valid = torch.arange(len(x)) % 3 != 0
    current = model._route(0, x, valid=valid)
    compiled = torch.compile(model._route, backend="eager", fullgraph=False)
    candidate = compiled(w, x, valid=valid)
    for a, b in zip(current, candidate):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    def grads(outputs):
        return torch.autograd.grad(sum(y.float().sum() for y in outputs[1:4]), (x, w))
    for a, b in zip(grads(current), grads(candidate)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_accumulated_loss_matches_sequential_reporting(tmp_path):
    engine = build(tmp_path)
    seen = []
    # The user-facing loss is a mean of detached, unscaled microbatch losses.
    kernel = engine.plan["cross_entropy"]["variant"]

    def record(*a, **kw):
        loss = kernel.fn(*a, **kw)
        seen.append(float(loss.detach()))
        return loss
    engine.plan["cross_entropy"]["variant"] = replace(kernel, fn=record)
    engine.recipe["aux_weight"] = 0
    stats = engine.train_step(0, 1)
    assert len(seen) == engine.res.accum > 1
    assert stats["loss"] == sum(seen) / len(seen)
    seen.clear()
    source = json.loads((tmp_path / 'mix.json').read_text())[0]['path']
    metrics = engine.evaluate(source, 4 * engine.res.ctx, batch=2)
    assert metrics["val_ce"] == sum(seen) / len(seen)
    assert engine.raw.training
