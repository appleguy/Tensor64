"""Teacher-forced, reply-local trigram unlikelihood for the T1 million-target fit.

Adapted from Welleck et al. (arXiv:1908.04319) and Li et al. (ACL 2020, 428).
Use only prior in-reply continuations. Never penalize the current label or EOS.
"""
import math

import torch
from torch.nn import functional as F

OBJECTIVE = "answer-ce-plus-reply-trigram-unlikelihood-v1"
_WEIGHT = 1.0
_log = []


def candidates(labels):
    """Sparse (flattened label position, wrong next ID) pairs in a CPU batch."""
    width = labels.size(1)
    pairs = []
    for row, sequence in enumerate(labels.tolist()):
        seen = {}
        prefix = ()
        for col, token in enumerate(sequence):
            if token == -100:
                prefix = ()
                seen.clear()
                continue
            if len(prefix) == 2:
                previous = seen.setdefault(prefix, set())
                for other in sorted(previous):
                    if other != token:
                        pairs.append((row * width + col, other))
                if token > 1:
                    previous.add(token)
            if token <= 1:
                prefix = ()
                seen.clear()
            else:
                prefix = (*prefix[-1:], token)
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def objective(logits, labels, pairs):
    """Sum CE and candidate penalties over the same number of supervised labels."""
    flat = logits.flatten(0, 1)
    ce = F.cross_entropy(flat, labels.flatten(), ignore_index=-100)
    if not len(pairs):
        return ce, ce.new_zeros(())
    pos, neg = pairs.unbind(1)
    rows = flat.index_select(0, pos).float()
    token = neg[:, None]
    selected = rows.gather(1, token).squeeze(1)
    others = rows.scatter(1, token, -torch.inf).logsumexp(1)
    # -log(1-p_neg), without cancellation or a zero gradient for confident loops.
    penalty = F.softplus(selected - others).sum() / labels.ne(-100).sum()
    return ce, penalty


def install(trainer, train):
    """Override only this dynamically loaded lean_reply instance's update."""
    _log.clear()
    indexed = [candidates(y) for _, y in train]
    n = sum(map(len, indexed))
    positions = sum(len(p[:, 0].unique()) for p in indexed)
    if not positions:
        raise ValueError("No competing reply continuations in the selected training stream")

    def update(net, optimizer, x, y, step, count):
        warm = min(16, count)
        progress = max(0, step - warm) / max(1, count - warm)
        optimizer.param_groups[0]["lr"] = (trainer.PEAK_LR * min(1, step / warm)
                                            * (.55 + .45 * math.cos(math.pi * progress)))
        optimizer.zero_grad(set_to_none=True)
        pairs = indexed[step - 1].to(y.device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits, aux, _ = net(x)
            ce, penalty = objective(logits, y, pairs)
            total = ce + _WEIGHT * penalty + .01 * aux
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        _log.append(penalty.detach())
        return torch.stack([ce.detach(), aux.detach(), norm])

    trainer.update = update
    return dict(ul_weight=_WEIGHT, ul_positions=positions, ul_candidates=n,
                ul_updates=sum(bool(len(p)) for p in indexed))


def metrics():
    return dict(step_reply_ul=torch.stack(_log).cpu().tolist() if _log else [])

# tensor64-training-lead-2 · Codex GPT-6 · 01a2c2f8-269f-7f31-be0d-9bfe3b3ee649 · trial-dlq.12.53.3
