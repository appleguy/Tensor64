"""HOST ABI v2 top-1 graph adapter; not an independent RSP implementation."""
import torch
import torch.nn.functional as F


def route_top1(model, router, h, collect_stats=True):
    """Choose lowest expert ID on equal finite FP32 logits; margin is diagnostic."""
    if model.cfg.top_k != 1:
        raise ValueError('ABI v2 adapter supports top_k=1 only')
    logits = F.linear(h.float(), model.routers[router].weight.float())
    if not bool(torch.isfinite(logits).all()):
        raise ValueError('router logits must be finite')
    probs = logits.softmax(-1)
    idx = logits.argmax(dim=-1, keepdim=True)
    w = probs.gather(-1, idx)
    ptop = w.detach().float().mean() if collect_stats else None
    if not model.cfg.moe_top1_raw_gate:
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
    elif model.cfg.moe_top1_st_gate:
        w = w / w.detach().clamp_min(1e-9)
    e = model.cfg.num_experts
    frac = F.one_hot(idx, e).sum(1).float().mean(0)
    balance = e * (frac * probs.mean(0)).sum()
    z = torch.logsumexp(logits, dim=-1).pow(2).mean()
    return idx, w, balance, z, ptop
