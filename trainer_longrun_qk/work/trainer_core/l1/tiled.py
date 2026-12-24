"""Tiled batched expert kernel for many narrow experts (std and half-shared forms).

torch._grouped_mm has a compiled kernel only for sm90+; on sm86/sm89 (3070, 4090) it loops over experts and
launches one small multiply each. Here routed rows are sorted by expert and cut into tiles of T rows, so
every projection is one batched multiply. The tile count is bounded by ceil(M/T)+E, so no host sync is needed.
The two inputs are gathered again in backward instead of being saved, which keeps memory small.
"""
import torch

DT = torch.bfloat16  # tests set float64
ACC = torch.float32
from torch.nn import functional as F


def plan(expert, experts, topk, tile):
    """expert: [N, K] ids. Returns slot tables and per-expert counts."""
    n, k = expert.shape
    flat = expert.reshape(-1)
    m = flat.numel()
    dev = flat.device
    keys, order = torch.sort(flat.to(torch.uint8) if experts <= 256 else flat.to(torch.int16), stable=True)
    end = torch.searchsorted(keys.to(torch.int32), torch.arange(experts, device=dev, dtype=torch.int32), right=True)
    counts = torch.diff(end, prepend=end.new_zeros(1))
    tiles_e = (counts + tile - 1) // tile
    cum = tiles_e.cumsum(0)
    total = (m + tile - 1) // tile + experts
    t = torch.arange(total, device=dev)
    e = torch.searchsorted(cum, t, right=True)
    live = e < experts
    e = e.clamp(max=experts - 1)
    first = (end - counts)[e] + (t - (cum - tiles_e)[e]) * tile
    row = first[:, None] + torch.arange(tile, device=dev)
    ok = live[:, None] & (row < end[e][:, None])
    slot_route = order[row.clamp(0, m - 1)]            # routed-row id of each slot
    token = torch.where(ok, slot_route // k, n).to(torch.int32)  # n = the zero pad row
    # inverse: the slot holding each routed row
    inv = torch.empty(m, dtype=torch.int64, device=dev)
    rank = torch.empty(m, dtype=torch.int64, device=dev)
    rank[order] = torch.arange(m, device=dev)
    ee = flat.long()
    local = rank - (end - counts)[ee]
    inv = ((cum - tiles_e)[ee] + local // tile) * tile + local % tile
    return e, token, inv, slot_route, ok, counts


def _pad(x):
    return torch.cat([x, x.new_zeros(1, x.size(1))])


def _take(x, token):
    return _pad(x).index_select(0, token.view(-1)).view(*token.shape, x.size(1))


def _combine(v, inv, n, k):
    """[tiles, T, C] bf16 -> [n, C] fp32 sum over the K routes of each token, in chunks to bound memory."""
    flat = v.reshape(-1, v.size(-1))
    out = torch.empty((n, v.size(-1)), dtype=ACC, device=v.device)
    inv = inv.view(n, k)
    step = 4096
    for i in range(0, n, step):
        j = inv[i:i + step]
        torch.sum(flat.index_select(0, j.reshape(-1)).view(len(j), k, -1), 1, dtype=ACC, out=out[i:i + step])
    return out


class Experts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, s, gate, up, down, mix, e, token, inv, slot_route, ok):
        n, k = mix.shape
        dt = DT
        a, b = a.to(dt), b.to(dt)
        g = torch.bmm(_take(a, token), gate.to(dt).index_select(0, e).transpose(1, 2))
        u = torch.bmm(_take(b, token), up.to(dt).index_select(0, e).transpose(1, 2))
        if s is not None:
            s = s.to(dt)
            u = torch.cat([u, _take(s, token)], -1)
        h = F.silu(g) * u
        w = torch.where(ok, mix.reshape(-1)[slot_route], 0).unsqueeze(-1)
        out = torch.bmm((h * w).to(dt), down.to(dt).index_select(0, e).transpose(1, 2))
        ctx.save_for_backward(a, b, s, gate, up, down, w, e, token, inv, g, u)
        ctx.nk = n, k
        return _combine(out, inv, n, k)

    @staticmethod
    def backward(ctx, dy):
        a, b, s, gate, up, down, w, e, token, inv, g, u = ctx.saved_tensors
        n, k = ctx.nk
        dt = DT
        experts = gate.size(0)

        def weight_grad(left, right, ref):              # sum of tile products, reduced in fp32
            part = torch.bmm(left.transpose(1, 2), right)
            return torch.zeros_like(ref).index_add_(0, e, part.to(ACC))

        gf, uf = g.to(ACC), u.to(ACC)
        h = (F.silu(g) * u)
        d = _take(dy.to(dt), token)
        ddown = weight_grad(d, (h * w).to(dt), down)
        dh = torch.bmm(d, down.to(dt).index_select(0, e)).to(ACC)
        del d
        dmix = torch.zeros(n * k, device=dy.device, dtype=ACC).copy_((dh * h).sum(-1).view(-1).index_select(0, inv)).view(n, k)
        dh = dh * w
        sig = torch.sigmoid(gf)
        du = (dh * gf * sig).to(dt)
        dg = (dh * uf * sig * (1 + gf * (1 - sig))).to(dt)
        del dh, gf, uf, sig, h
        p = up.size(1)
        dgate = weight_grad(dg, _take(a, token), gate)
        da = _combine(torch.bmm(dg, gate.to(dt).index_select(0, e)), inv, n, k)
        dup = weight_grad(du[..., :p], _take(b, token), up)
        db = _combine(torch.bmm(du[..., :p], up.to(dt).index_select(0, e)), inv, n, k)
        ds = _combine(du[..., p:], inv, n, k) if s is not None else None
        return da, db, ds, dgate, dup, ddown, dmix, None, None, None, None, None


def tiled_experts(u1, u2, shared, expert, gate, up, down, mix, tile):
    e, token, inv, slot_route, ok, counts = plan(expert, gate.size(0), expert.size(1), tile)
    return Experts.apply(u1, u2, shared, gate, up, down, mix, e, token, inv, slot_route, ok), counts
