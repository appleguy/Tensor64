"""Synthetic CPU checks of the shared M1 recipe and native trainer."""
import json
import subprocess
import sys

import pytest

from training.identity import check_arm
from training.longrun import L1, PACKAGE, prepare


@pytest.mark.parametrize("passes", [2, 3])
def test_m1_cpu(passes, tmp_path):
    env = dict(T64_M1="1", T64_PASSES=str(passes), T64_EXPERTS="2",
               T64_EXPERT_HIDDEN="16", T64_HYBRID_SHARED="8", T64_TOPK="1", T64_PREGATE="1",
               T64_CONTEXT="512", T64_ENGRAM_O3_BITS="10", T64_ENGRAM_O4_BITS="10",
               T64_OPT="muon", T64_TILE="0")
    spec = tmp_path / "next.json"
    spec.write_text(json.dumps(dict(env=env, parent_step=None, looks=[2],
                                    stop=2, checkpoint_every=2)))
    prepare(PACKAGE / "inputs/ctrl", spec, tmp_path)
    resolved = check_arm(tmp_path / "arm")["resolved"]
    assert resolved.get("lineage") is None
    assert all(resolved["env"][key] == value for key, value in env.items())
    subprocess.run([sys.executable, "-B", "-c", _CPU_CHECK, str(L1),
                    json.dumps(resolved["env"]), str(passes)],
                   cwd=PACKAGE, check=True)


_CPU_CHECK = r"""
import json
from pathlib import Path
import sys

import torch
from training.fit import execution_path, load_trainer

torch.set_num_threads(1)
passes = int(sys.argv[3])
lib = load_trainer(Path(sys.argv[1]), json.loads(sys.argv[2]), cpu=True)
model = lib.model
assert "T64_M1" in execution_path(lib, "keras")[1]
assert "train.py" in lib.pins
model.BANKS = (1 << 14,) + (32,) * 7
ids = torch.tensor([[1, 2, 3, 4, 5]])
pos = torch.arange(ids.shape[1]).unsqueeze(0)
args = (ids, torch.zeros_like(ids), pos)

torch.manual_seed(73)
net = model.R1(gqa=True, grouped=True)
added = {n: p for n, p in net.named_parameters() if n.startswith("m1_")}
assert sum(p.numel() for p in added.values()) == {2: 3604, 3: 6686}[passes]
assert torch.all(net.m1_state_mix == 1)
assert all(torch.count_nonzero(p) == 0 for n, p in added.items() if n != "m1_state_mix")
logits, loads = net(*args)
assert logits.shape == (*ids.shape, 2048)
assert loads.shape == (passes * 5, 2)

if passes == 3:
    model.M1 = False
    torch.manual_seed(73)
    n1 = model.R1(gqa=True, grouped=True)
    assert all(torch.equal(v, net.state_dict()[n]) for n, v in n1.state_dict().items())
    with torch.no_grad():
        baseline, baseline_loads = n1(*args)
    assert torch.equal(logits, baseline)
    assert torch.equal(loads, baseline_loads)
    model.M1 = True

optimizer, _, _ = lib.train.optimizers(net)
no_decay = {id(p) for group in optimizer.adamw.param_groups
            if group["weight_decay"] == 0 for p in group["params"]}
assert {id(p) for p in added.values()} <= no_decay
logits.square().mean().backward()
for param in added.values():
    assert param.grad.isfinite().all() and torch.count_nonzero(param.grad)
with torch.no_grad():
    net.m1_anchor_mix[5] = 0.2
    changed, _ = net(*args)
assert not torch.equal(logits, changed)
"""
