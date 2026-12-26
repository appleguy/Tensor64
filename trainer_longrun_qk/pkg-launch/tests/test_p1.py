"""CPU smoke test of the native P1 trainer and causal shared memory."""
import json
import subprocess
import sys

from training.longrun import L1, PACKAGE


def test_p1_untied_depth_and_memory():
    env = dict(T64_P1="1", T64_PKM="8", T64_PKM_KNN="4", T64_PKM_BN="0",
               T64_PKM_HEADS="2", T64_PKM_HALF="8", T64_EXPERTS="4", T64_TOPK="2",
               T64_EXPERT_HIDDEN="16", T64_SHARED_FFN="64",
               T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh", T64_TILE="0")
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
assert "T64_P1" in execution_path(lib, "keras")[1] and "pkm.py" in lib.pins
lib.model.BANKS = (1 << 14,) + (32,) * 7
net = lib.model.R1(gqa=True, grouped=True)
assert len(net.core) == len({id(block.gate) for block in net.core}) == 10
assert all(not block.adapters and block.attention.gate_weight is not None for block in net.core)
ids = torch.tensor([[1, 2, 3, 4, 5]])
def forward(tokens):
    return net(tokens, torch.zeros_like(tokens), torch.arange(tokens.size(1))[None])

with patch.object(net.pkm, "forward", wraps=net.pkm.forward) as reads:
    logits, loads = forward(ids)
    assert reads.call_count == 2 and loads.shape == (10, 4)
logits.square().mean().backward()
assert torch.count_nonzero(net.pkm.values.grad)
assert not torch.count_nonzero(net.p1_memory_gate.grad)
with torch.no_grad():
    # A real first write makes the address and gate learnable.
    net.pkm.values.add_(net.pkm.values.grad, alpha=-1)
net.zero_grad(set_to_none=True)
logits, _ = forward(ids)
logits.square().mean().backward()
for grad in (net.p1_memory_gate.grad, net.pkm.keys.grad, net.pkm.query.weight.grad):
    assert grad.isfinite().all() and torch.count_nonzero(grad)
assert (net.p1_memory_gate.grad.abs().sum(dim=1) > 0).all()
with torch.no_grad():
    changed_suffix = ids.clone()
    changed_suffix[:, 3:] = 1
    torch.testing.assert_close(forward(changed_suffix)[0][:, :3], logits[:, :3])
"""
