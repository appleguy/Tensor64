"""Muon step for the hidden matrices: reference (one Newton-Schulz per matrix)
and batched (one Newton-Schulz per group of equal-shape matrices).

Math is the Moonlight scaling used by the live runs:
step = lr * 0.2 * sqrt(max(dim)) * orthogonalised(grad + momentum * m),
with decoupled weight decay. State (`m` per parameter) is unchanged, so a saved
Muon state loads into either class.
"""
from __future__ import annotations

import math

import torch

from ..registry import Needs, Variant

OPS = "muon"


def is_muon(name, p):
    n = name.replace("_orig_mod.", "")
    return p.ndim >= 2 and (".attn." in n or ".shared_ffn." in n or ".experts." in n
                            or n in ("engram.k_proj.weight", "engram.v_proj.weight"))


@torch.no_grad()
def newton_schulz(x, iters=5):
    x = x / (x.flatten(1).norm(dim=1).view(-1, *([1] * (x.dim() - 1))) + 1e-12)
    x = x.to(torch.bfloat16)
    for _ in range(iters):
        g = x @ x.mT
        x = 3.4445 * x + (-4.7750 * g + 2.0315 * (g @ g)) @ x
    return x.float()


class Muon(torch.optim.Optimizer):
    """Reference: one matrix at a time (as in the live recipe)."""

    def __init__(self, params, lr=2e-3, momentum=0.95, weight_decay=0.05):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                st["m"].mul_(grp["momentum"]).add_(p.grad)
                u = p.grad.add(st["m"], alpha=grp["momentum"])
                u = u.view(-1, *u.shape[-2:])
                t = u.shape[1] > u.shape[2]
                up = newton_schulz(u.mT if t else u)
                up = (up.mT if t else up).reshape(p.shape)
                p.mul_(1 - grp["lr"] * grp["weight_decay"])
                p.add_(up, alpha=-grp["lr"] * 0.2 * math.sqrt(max(p.shape[-2:])))


class BatchedMuon(Muon):
    """Same step, one Newton-Schulz per equal-shape group."""

    @torch.no_grad()
    def step(self):
        for grp in self.param_groups:
            groups = {}
            for p in grp["params"]:
                if p.grad is not None:
                    groups.setdefault(tuple(p.shape), []).append(p)
            for shape, ps in groups.items():
                ups = [p.grad.add(self.state[p].setdefault("m", torch.zeros_like(p))
                                  .mul_(grp["momentum"]).add_(p.grad), alpha=grp["momentum"])
                       for p in ps]
                stack = torch.stack(ups)
                t = stack.shape[-2] > stack.shape[-1]
                up = newton_schulz(stack.mT if t else stack)
                up = (up.mT if t else up)
                a = -grp["lr"] * 0.2 * math.sqrt(max(shape[-2:]))
                for p, u in zip(ps, up):
                    p.mul_(1 - grp["lr"] * grp["weight_decay"])
                    p.add_(u.reshape(p.shape), alpha=a)


def make_reference(params, **kw):
    return Muon(params, **kw)


def make_batched(params, **kw):
    return BatchedMuon(params, **kw)


def register(reg):
    reg.add(Variant(OPS, "reference", make_reference, Needs(), "one NS per matrix"))
    reg.add(Variant(OPS, "batched", make_batched, Needs(device=("cpu", "cuda")),
                    "one NS per equal-shape group"))
