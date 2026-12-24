"""Independent boundary and exact-width eager/fast L1 launch checks."""
import argparse
import json

import numpy as np
import torch

from .data import rows
from .model import Attention, EXPERTS, R1, grouped_experts, histories, ngram_keys, reference_experts


def packing():
    stream = np.array([5] * 126 + [11, 12, 0, 7, 9, 0], dtype=np.uint16)
    packed = rows(stream)
    assert packed[0, 1, -1] == 0 and packed[0, 4, -1] == 1
    assert packed[1, 4, 0] == 0 and packed[1, 3, 1] == 0
    keys, present = ngram_keys(torch.tensor([[17, 4, 7, 11]]), torch.arange(4)[None])
    assert keys[0, -1].tolist() == [14347, 4706185, 5622799, 6922321, 7523196, 7687546, 8078010, 8340710], keys
    assert present.sum(1).tolist() == [[3, 2, 2, 2, 1, 1, 1, 1]]


def attention(device):
    torch.manual_seed(83)
    x = torch.randn(1, 13, 512, device=device)
    geometry = histories(torch.zeros(1, 13, device=device, dtype=torch.long),
                         torch.arange(13, device=device)[None])
    attn = Attention().to(device)
    read, keys = attn(x, geometry)
    same, _ = attn(x + read, geometry, kv=keys)
    all_grads = torch.autograd.grad((read + same).square().sum(), attn.k.weight, retain_graph=True)[0]
    detached, _ = attn(x + read, geometry, kv=tuple(a.detach() for a in keys))
    detached_grads = torch.autograd.grad((read + detached).square().sum(), attn.k.weight)[0]
    assert torch.equal(same, detached)
    assert (all_grads - detached_grads).norm() > all_grads.norm() * .1


def isolation(device):
    model = R1().to(device)
    x = torch.tensor([[11, 14, 0, 21, 97, 6, 0, 0]], device=device)
    segment = torch.tensor([[0, 0, 0, 1, 1, 1, 1, -1]], device=device)
    position = torch.tensor([[0, 1, 2, 0, 1, 2, 3, -1]], device=device)
    with torch.no_grad():
        a, loads = model(x, segment, position)
        x[:, :2] = 19
        b, _ = model(x, segment, position)
    torch.testing.assert_close(a[:, 3:7], b[:, 3:7], rtol=0, atol=2e-6)
    assert loads.sum(1).tolist() == [14] * 15


def grouped(device):
    torch.manual_seed(12)
    # Forced hot pair and empty groups. Large gate/up differences expose accidental aliasing.
    g, u = [torch.randn(64, 512, device=device).requires_grad_() for _ in range(2)]
    weights = tuple(torch.randn(EXPERTS, 512, 512, device=device).mul_(.02).requires_grad_() for _ in range(3))
    ids = torch.tensor([3, 7] * 32, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = reference_experts(g, u, ids, *weights)
        actual = grouped_experts(g, u, ids, *weights)
    diffs = []
    grad = torch.randn_like(expected)
    want = torch.autograd.grad(expected, (g, u, *weights), grad)
    got = torch.autograd.grad(actual, (g, u, *weights), grad)
    for left, right in zip((expected, *want), (actual, *got)):
        torch.testing.assert_close(left, right, atol=.018, rtol=.035)
        diffs.append((left - right).abs().max().item())
    return diffs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--grouped", action="store_true")
    a = p.parse_args()
    device = torch.device("cuda" if a.cuda else "cpu")
    packing()
    attention(device)
    isolation(device)
    errors = grouped(device) if a.grouped else None
    print(json.dumps({"packing": "pass", "reread_gradient": "pass",
                      "segment_isolation": "pass", "routed_counts": "pass", "grouped_max_abs": errors}))


if __name__ == "__main__":
    main()
