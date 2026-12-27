"""KD loss option. With KD off, `loss_terms` returns the baseline CE sum object unchanged."""
from __future__ import annotations

from dataclasses import dataclass

import math

import torch
from torch.nn import functional as F

MASS_TOL = 1e-3     # |sum(top-k probs) + tail - 1| allowed on a valid position (float32 storage)


def check_partition(q, q_tail, mask, tol=MASS_TOL, strict_masked=True):
    """Raise unless the cached partition is finite, non-negative and normalised on every valid position."""
    q, q_tail, valid = q.float(), q_tail.float(), mask.reshape(q.shape[:-1]) != 0
    if not (bool(torch.isfinite(q).all()) and bool(torch.isfinite(q_tail).all())):
        raise ValueError("teacher probabilities or tail mass are not finite")
    if bool((q < 0).any()) or bool((q_tail < 0).any()):
        raise ValueError("teacher probabilities or tail mass are negative")
    total = q.sum(-1) + q_tail
    bad = valid & ((total - 1).abs() > tol)
    if bool(bad.any()):
        raise ValueError(f"teacher partition not normalised on {int(bad.sum())} valid positions "
                         f"(worst {float((total - 1).abs()[valid].max()):.3g} > {tol})")
    if strict_masked and bool(((~valid) & (total != 0)).any()):
        raise ValueError("teacher mass present at masked positions")


def baseline_ce(logits, y, mask):
    """The pinned trainer's masked_ce (distributed.py), reproduced for CPU use and tests."""
    return (F.cross_entropy(logits.float(), y, reduction="none") * mask).sum()


def partition_ce(logits, idx, q, q_tail, mask):
    """Soft CE over the teacher's selected classes and the rest as one event.

    logsumexp on the complement keeps probability and gradient on every
    unlisted legal token. The small normalization corrects fp16 storage
    error on all buckets together, including the teacher's fp32 tail.
    """
    logits = logits.float()
    ids = idx.masked_fill(~mask.bool().unsqueeze(-1), 2)
    top = logits.gather(-1, ids)
    rest = logits.scatter(-1, ids, -torch.inf).logsumexp(-1, keepdim=True)
    grouped = torch.cat((top, rest), dim=-1)
    target = torch.cat((q.float(), q_tail.float().unsqueeze(-1)), dim=-1)
    target = target / target.sum(-1, keepdim=True).clamp_min(1e-12)
    target = target * mask.unsqueeze(-1)
    return F.cross_entropy(grouped.flatten(0, 1), target.flatten(0, 1), reduction="sum")


@dataclass(frozen=True)
class KDOptions:
    weight: float = 0.0           # 0 = off
    temperature: float = 1.0
    renorm_topk: bool = False     # True: compare distributions renormalised over the top-k set only

    def __post_init__(self):
        if not (math.isfinite(self.weight) and math.isfinite(self.temperature)):
            raise ValueError("KD weight and temperature must be finite")
        if self.weight < 0 or self.temperature <= 0:
            raise ValueError("KD weight must be >= 0 and temperature > 0")
        if self.temperature != 1.0 and not self.renorm_topk:
            # The cache stores the T=1 partition (top-k plus one tail bucket). A tempered full-vocabulary teacher
            # cannot be rebuilt from it, so the only supported tempered target is the conditional one on the top-k set.
            raise ValueError("temperature != 1 needs renorm_topk=True (tempered conditional KL on the cached top-k "
                             "set); the exact full-vocabulary partition exists only at T=1")

    @property
    def on(self):
        return self.weight > 0

    @property
    def exact_partition(self):
        return self.temperature == 1.0 and not self.renorm_topk


def kd_sum(logits, idx, q, q_tail, mask, options: KDOptions):
    """Sum over valid targets of weight * KL(teacher || student) on the cached partition.

    exact_partition (T=1, no renorm): top-k ids plus one lumped tail bucket, as in the earlier screens.
    renorm_topk (required for T != 1): conditional on the cached top-k set. Teacher q^(1/T) and student logits/T
    are renormalised over that set, which is exactly the tempered softmax restricted to it; scaled by T^2.
    This is not the full-vocabulary tempered KL and ignores the tail; k >= 2 is required.
    """
    # The cache already proved zero mass outside its own validity mask; here extra exclusions (overlap prefix) apply.
    check_partition(q, q_tail, mask, strict_masked=False)
    valid = mask.reshape(q.shape[:-1]) != 0
    if not bool(torch.isfinite(logits.float()[valid]).all()):
        raise ValueError("student logits are not finite at valid positions")
    mask = mask.to(torch.float32)
    q = q.float().clamp_min(0.0)
    if options.exact_partition:
        logp = torch.log_softmax(logits.float(), -1)
        top_logp = logp.gather(-1, idx)
        q_pos = q > 0
        kl = torch.where(q_pos, q * (q.clamp_min(1e-30).log() - top_logp), torch.zeros_like(q)).sum(-1)
        if idx.size(-1) < logp.size(-1):
            topmask = torch.zeros(logp.shape, dtype=torch.bool).scatter_(-1, idx, True)
            tail_logp = logp.masked_fill(topmask, float("-inf")).logsumexp(-1)
            t = q_tail.float().clamp_min(0.0)
            ok = t > 0
            kl = kl + torch.where(ok, t * (t.clamp_min(1e-30).log() - tail_logp), torch.zeros_like(t))
        elif bool((q_tail > 0).any()):
            raise ValueError("tail mass with a full-vocabulary top-k")
        return options.weight * (kl * mask).sum()
    if idx.size(-1) < 2:
        raise ValueError("renorm_topk needs k >= 2: a one-element conditional distribution carries no signal")
    T = options.temperature
    s = torch.log_softmax(logits.float().gather(-1, idx) / T, -1)
    t = torch.where(q > 0, q.clamp_min(1e-30).log() / T, torch.full_like(q, float("-inf")))
    t = torch.log_softmax(t, -1)
    kl = torch.where(q > 0, t.exp() * (t - s), torch.zeros_like(q)).sum(-1)
    return options.weight * T * T * (kl * mask).sum()


def loss_terms(logits, y, mask, *, options: KDOptions | None = None, chunk=None, ce_fn=baseline_ce):
    """(ce_sum, kd_sum). Divide the total by the global valid-target count, as the trainer does for CE.

    `ce_fn(logits, y, mask)` is the trainer's own masked CE. With KD off it is returned untouched and the
    second term is None, so the call is bit-identical to the baseline.
    """
    ce = ce_fn(logits, y, mask)
    if options is None or not options.on:
        return ce, None
    if chunk is None:
        raise ValueError("KD is on but no teacher chunk was supplied")
    idx, q, q_tail = chunk
    # The trainer flattens (rows, T) before CE; accept either layout.
    if logits.numel() // logits.shape[-1] != idx.shape[0] * idx.shape[1] or logits.shape[-1] <= int(idx.max()):
        raise ValueError("teacher chunk shape does not match the student logits")
    logits = logits.reshape(*idx.shape[:2], logits.shape[-1])
    return ce, kd_sum(logits, idx, q, q_tail, mask.reshape(idx.shape[:2]), options)
