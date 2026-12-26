"""CPU smoke test of the native P1 trainer and causal shared memory."""
import json
import subprocess
import sys

from training.longrun import L1, PACKAGE


def test_p1_untied_depth_and_memory():
    env = dict(T64_P1="1", T64_PKM="8", T64_PKM_KNN="4", T64_PKM_BN="0",
               T64_PKM_HEADS="2", T64_PKM_HALF="8", T64_EXPERTS="4", T64_TOPK="2",
               T64_EXPERT_FORM="hybrid", T64_EXPERT_HIDDEN="128", T64_HYBRID_SHARED="96",
               T64_EXPERT_GAIN="2.828",
               T64_SHARED_FFN="64", T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh",
               T64_TILE="256", T64_OPT="muon")
    # The shared loader pins process-wide trainer settings. Keep this test isolated.
    subprocess.run([sys.executable, "-B", "-c", _CHECK, json.dumps(env), str(L1)],
                   cwd=PACKAGE, check=True)


_CHECK = r"""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from training.fit import execution_path, load_trainer

torch.set_num_threads(1)
torch.manual_seed(73)
lib = load_trainer(Path(sys.argv[2]), json.loads(sys.argv[1]), cpu=True)
from l1 import tiled
assert "T64_P1" in execution_path(lib, "keras")[1] and "pkm.py" in lib.pins
lib.model.BANKS = (1 << 14,) + (32,) * 7
net = lib.model.R1(gqa=True, grouped=True)
assert len(net.core) == len({id(block.gate) for block in net.core}) == 10
assert all(not block.adapters and block.attention.gate_weight is not None for block in net.core)
assert all(block.up.size(1) == 32 and block.up_shared.size(0) == 96 for block in net.core)
ids = torch.tensor([[1, 2, 3, 4, 5]])
def forward(tokens):
    return net(tokens, torch.zeros_like(tokens), torch.arange(tokens.size(1))[None])

assert [name for name in net.state_dict() if name.startswith("pkm.") and name.endswith(".values")] == ["pkm.values"]
assert net.pkm.keys is not net.pkm.deep.keys and net.pkm.query.weight is not net.pkm.deep.query.weight
optimizer, _, _ = lib.train.optimizers(net)
groups = optimizer.adamw.param_groups
for name, param in net.pkm.named_parameters():
    (group,) = [g for g in groups if any(p is param for p in g["params"])]
    expected = lib.train.RF.PKM_VALUE_MULT if name == "values" else lib.train.RF.PKM_KEY_MULT
    assert group["lr_mult"] == expected and group["weight_decay"] == 0
    assert not any(p is param for g in optimizer.muon.param_groups for p in g["params"])
with (patch.object(net.pkm, "forward", wraps=net.pkm.forward) as early,
      patch.object(net.pkm.deep, "forward", wraps=net.pkm.deep.forward) as late,
      patch.object(tiled, "tiled_experts", wraps=tiled.tiled_experts) as experts):
    logits, loads = forward(ids)
    assert early.call_count == late.call_count == 1 and loads.shape == (10, 4)
    assert late.call_args.kwargs["values"] is net.pkm.values
    assert experts.call_count == 10 and experts.call_args.args[-1] == 256
logits.square().mean().backward()
assert torch.count_nonzero(net.pkm.values.grad)
assert not torch.count_nonzero(net.pkm.read_gate.weight.grad)
for weight in (net.core[0].up, net.core[0].up_shared):
    assert weight.grad.isfinite().all() and torch.count_nonzero(weight.grad)
with torch.no_grad():
    # A real first write makes the address and gate learnable.
    net.pkm.values.add_(net.pkm.values.grad, alpha=-1)
net.zero_grad(set_to_none=True)
logits, _ = forward(ids)
logits.square().mean().backward()
for layer in (net.pkm, net.pkm.deep):
    for param in (layer.keys, layer.query.weight, layer.read_gate.weight, layer.read_up.weight):
        assert param.grad.isfinite().all() and torch.count_nonzero(param.grad)
with torch.no_grad():
    changed_suffix = ids.clone()
    changed_suffix[:, 3:] = 1
    torch.testing.assert_close(forward(changed_suffix)[0][:, :3], logits[:, :3])
    # A populated bank should retain its relative influence as the stream grows.
    net.pkm.values.fill_(0.01)
    hidden = torch.randn(1, 5, 512)
    live = torch.arange(5)
    for layer in (net.pkm, net.pkm.deep):
        small = layer(hidden, live, values=net.pkm.values) - hidden
        large = layer(hidden, live, onto=4 * hidden, values=net.pkm.values) - 4 * hidden
        assert small.norm() / hidden.norm() > 0.01
        torch.testing.assert_close(large, 4 * small, atol=2e-6, rtol=1e-4)
"""
