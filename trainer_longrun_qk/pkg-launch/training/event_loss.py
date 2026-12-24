"""Native PyTorch KD on shared byte/EOS events, independent of the old same-ID cache."""
from __future__ import annotations

import torch
import torch.nn.functional as F

SUPPORTED = 257  # byte 0..255 and EOS; index 257 in a target is unsupported mass


def marginal_logits(token_logits, token_to_event):
    """Log-sum-exp across N1 token IDs for each of the supported events.

    Only pass selected prefix logits, with shape [positions, vocabulary]. The
    first-byte map is a long vector; each byte and EOS must be represented.
    """
    if (token_logits.ndim != 2 or not token_logits.is_floating_point()
            or token_to_event.shape != token_logits.shape[-1:]
            or token_to_event.dtype != torch.long):
        raise ValueError("student shape")
    ids = token_to_event.expand_as(token_logits)
    z = token_logits.float()
    base = z.new_full((len(z), SUPPORTED), -torch.inf)
    peaks = base.scatter_reduce(1, ids, z.detach(), reduce="amax")
    offsets = (z - peaks.gather(1, ids)).exp()
    groups = torch.zeros_like(peaks).scatter_add(1, ids, offsets)
    return peaks + groups.log()


def event_ce(student_events, teacher, valid, *, reduction="mean"):
    """Use the stock soft-label CE. Leave unmatched teacher mass out of the sum.

    Invalid slots contribute zero. Use sum with an update-wide denominator when
    accumulating gradients over more than one microbatch. An all-OTHER site
    remains in that denominator with a zero gradient.
    """
    if (student_events.ndim != 2 or student_events.size(1) != SUPPORTED
            or not student_events.is_floating_point()
            or teacher.shape != (len(student_events), SUPPORTED+1)
            or not teacher.is_floating_point()
            or valid.shape != (len(teacher),) or valid.dtype != torch.bool):
        raise ValueError("event tensor shape or dtype")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("unsupported reduction")
    # Ignore masked positions even if they have no teacher record.
    target = torch.where(valid[:, None], teacher.detach().float(), 0.)
    logits = torch.where(valid[:, None], student_events.float(), 0.)
    if not bool((torch.isfinite(logits).all() & (target >= 0).all()
                 & ((target.sum(-1) - valid.float()).abs() < 1.e-5).all())):
        raise ValueError("invalid probability distribution or student event support")
    loss = F.cross_entropy(logits, target[:, :SUPPORTED], reduction="none")
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / valid.sum().clamp_min(1)
