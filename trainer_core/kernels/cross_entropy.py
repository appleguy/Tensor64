"""Cross-entropy over the tied 2K head: reference (explicit float32 cast) and
two fast variants that avoid materialising a full float32 copy of the logits.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..registry import Needs, Variant

OPS = "cross_entropy"


def reference(logits, targets, vocab):
    return F.cross_entropy(logits.reshape(-1, vocab).float(), targets.reshape(-1))


def native(logits, targets, vocab):
    """No float32 cast of the whole (N, vocab) tensor: CE upcasts internally."""
    return F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1))


def chunked(logits, targets, vocab, rows: int = 4096):
    """Row chunks: peak extra memory is one chunk, gradient is identical."""
    lg = logits.reshape(-1, vocab)
    tg = targets.reshape(-1)
    total, seen = None, 0
    for i in range(0, lg.shape[0], rows):
        part = F.cross_entropy(lg[i:i + rows].float(), tg[i:i + rows], reduction="sum")
        total = part if total is None else total + part
        seen += tg[i:i + rows].numel()
    return total / seen


def register(reg):
    reg.add(Variant(OPS, "reference", reference, Needs(), "float32 cast then CE"))
    reg.add(Variant(OPS, "native", native, Needs(), "CE on the autocast dtype, no full copy"))
    reg.add(Variant(OPS, "chunked", chunked, Needs(compile=False), "row-chunked CE, flat extra memory"))
