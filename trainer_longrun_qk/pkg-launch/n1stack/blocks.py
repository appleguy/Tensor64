"""N1 control-family blocks bound to the supplied trainer library.

A single registry owns parameters and buffers. The Keras graph supplies call
order, visit arguments and all carried tensors, including the KEEP8 anchors.
"""
from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F

from .graph import GEOMETRY, arm_of, read


def select(score, offset, anchor=None):
    """Select in adjusted score order, weight using current unadjusted scores."""
    adjusted = score.detach() + offset
    if anchor is None:
        ids = adjusted.argsort(dim=-1, descending=True, stable=True)[:, :32]
    else:
        if (anchor.dtype != torch.int64 or anchor.shape != (len(score), 8)
                or anchor.device != score.device):
            raise ValueError("KEEP8 expects eight live first-visit IDs per token")
        available = adjusted.scatter(1, anchor, float("-inf"))
        fresh = available.argsort(dim=-1, descending=True, stable=True)[:, :24]
        ids = torch.cat((anchor, fresh), dim=1)
    weights = score.gather(1, ids)
    return ids, weights / weights.sum(1, keepdim=True).clamp_min(1e-9)


class Stage(nn.Module):
    def __init__(self, base, library, call, arm, expert_op):
        super().__init__()
        self.base = base
        self.lib = library
        self.role = call.layer
        self.visit = call.visit
        self.arm = arm
        self.expert_op = expert_op

    def forward(self, x, *args):
        m, b = self.lib, self.base
        if b.qat is not None:
            raise ValueError("QAT needs a separately registered quantized implementation")
        if self.role == "stem":
            segment, pos = args
            geometry = m.histories(segment, pos)
            # Chat routes every position, then removes masked positions from counts.
            # Carry just those indices through Keras once for all fifteen visits.
            selected = segment < 0 if self.arm in ("chat16", "chat8") else segment >= 0
            indices = selected.flatten().nonzero().flatten()
            h = b.dense_visit(b.embedding(x), b.dense[0], 0, geometry)
            h = b.engram(h, x, pos, qat=None)
            return b.dense_visit(h, b.dense[1], 1, geometry), indices, *geometry
        indices, mask, cos, sin, *extra = args
        geom = (mask, cos, sin)
        if self.role == "head":
            if len(extra) != m.SITES:
                raise ValueError("Missing per-visit router counts")
            b.keep_fwd += 1
            x = b.dense_visit(x, b.dense[2], m.SITES + 2, geom)
            return F.linear(m.norm(x, b.final_gain), b.embedding.weight).float(), torch.stack(extra)
        visit = self.visit
        index = "ABCDE".index(self.role.removeprefix("core_"))
        site = 5 * visit + index
        needs_anchor = self.arm == "keep8" and visit > 0
        if len(extra) != int(needs_anchor):
            raise ValueError("Unexpected carried routing tensor")
        core = b.core[index]
        if self.arm in ("chat16", "chat8"):
            # Same compiled kernels and padding correction as the route-all trainer.
            x, z16, expert, mix, u1, u2 = m.visit_region(
                core.attention, core.router, b.wide, x, geom, b.gqa, b.attention_gain[site+2],
                b.reread_gain[visit] if index == 4 else None, b.ffn_gain[site+2], b.route_offset[site])
            shared = F.linear(u2, core.up_shared)
            change, counts = self.expert_op(u1, u2, shared, expert, core.gate, core.up,
                                            core.down, mix, None)
            dead = indices
            keep = x.new_ones((expert.shape[0], 1), dtype=torch.float32).index_fill_(0, dead, 0)
            result = m.tail_region(change, m.MOE_GAIN, core.shared, core.adapters[visit-1] if visit else None,
                                   z16, x, keep)
            if dead.numel():
                counts = counts - torch.bincount(expert[dead].flatten(), minlength=m.EXPERTS).to(counts.dtype)
            return result, counts
        live = indices
        asks = getattr(m.RF, "PKM", 0) and visit == 1 and index == 0  # learned lookup, query after pass 1
        asked = x
        if asks and not m.RF.PKM_LATE:
            x = b.pkm(x, live)
        before = x
        gain = b.attention_gain[site+2]
        readout, kv = core.attention(m.norm_in(x, gain), geom, gqa=True)
        if index == 4:
            x, h = m.add_norm(x, readout, b.reread_gain[visit])
            readout, _ = core.attention(h, geom, kv=kv, gqa=True)
        x = x + readout
        z, z16 = m.norm_dual(x.flatten(0, 1)[live], b.ffn_gain[site+2])
        zr = m.norm(before.flatten(0, 1)[live], gain)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = core.router(zr)
            if self.arm == "passbias" and visit:
                logits = logits + b.pass_bias[visit-1, index].float()
            score = logits.sigmoid()
        offset = b.route_offset[site]
        expert, mix = select(score, offset, extra[0] if needs_anchor else None)
        if b.route_log is not None:
            with torch.no_grad():
                sc = score.detach().float()
                prob = sc / sc.sum(1, keepdim=True).clamp_min(1e-9)
                ranked = (sc + offset).topk(33, dim=1).values
                entropy = -(prob * prob.clamp_min(1e-12).log()).sum(1)
                b.route_log.append((visit,index,expert.detach().cpu(),entropy.cpu(),
                                    (ranked[:,31]-ranked[:,32]).cpu()))
        if self.arm == "keep8":
            if b.keep_mass.device != mix.device:
                b.keep_mass = b.keep_mass.to(mix.device)
            b.keep_mass[site] += mix.detach()[:, :8].sum() / max(mix.size(0), 1)
        u1 = m.rms(z + b.wide(z16, qat=None))
        u2 = m.rms(u1 + b.wide(u1, qat=None))
        shared = F.linear(u2, core.up_shared)
        change, counts = self.expert_op(u1, u2, shared, expert, core.gate, core.up,
                                        core.down, mix, None if m.TILE == 1 else m.TILE)
        change = change * m.MOE_GAIN + core.shared(z16, qat=None)
        if visit:
            change = change + core.adapters[visit-1](z16).float()
        result = x.flatten(0, 1).index_add(0, live, change.to(x.dtype)).reshape_as(x)
        if asks and m.RF.PKM_LATE:  # added one core later (to this core's output)
            result = b.pkm(asked, live, onto=result)
        if self.arm == "keep8" and not visit:
            return result, counts, expert[:, :8].contiguous()
        return result, counts


def stages(raw, base, *, expert_op=None):
    """Refuse a training model whose geometry or active features disagree with the graph."""
    arm = arm_of(raw)
    m = import_module(type(base).__module__)
    n, k, hidden, shared = GEOMETRY[arm]
    if arm in ("chat16", "chat8") and (
            not (m.COMPILE_VISIT and m.COMPILE_ROUTE and m.ROUTE_ALL and m.COMPILE_TAIL)
            or m.FLEX_ATTN or m.TILE != 1 or m.RF.PKM or m.RF.ENGRAM_SITE2):
        raise ValueError("Chat requires compiled single-read visits and tensor masks")
    if (m.WIDTH,m.EXPERTS,m.TOPK,m.EXPERT_HIDDEN,m.SHARED_FFN,m.HYBRID_SHARED,
            m.SITES,m.EXPERT_FORM) != (512,n,k,hidden,shared,hidden//2,15,"hybrid"):
        raise ValueError("Unexpected trainer geometry")
    if (m.KEEP, m.RF.PASS_BIAS) != (8 if arm=="keep8" else 0, arm=="passbias"):
        raise ValueError("Trainer flags do not match the declared routing arm")
    if (m.HOLD or m.ROUTER_IN16 or m.ROUTER_QBITS or m.HIST is not None or m.RF.DS or
            m.RF.PASS_EMBED or m.RF.ROUTER_TEMP != 1 or m.TILE < 1 or base.qat is not None
            or not (m.PREGATE and base.grouped and base.gqa and base.backend=="torch")):
        raise ValueError("Unregistered N1 variant or backend")
    if arm=="passbias" and tuple(base.pass_bias.shape)!=(2,5,256):
        raise ValueError("Bias registry must have two visit deltas per core")
    if expert_op is None:
        name = "ragged" if m.TILE==1 else "tiled"
        expert_op = getattr(import_module(m.__package__+"."+name),name+"_experts")
    return {i-1:Stage(base,m,call,arm,expert_op) for i,call in enumerate(read(raw))}


def executable(raw, base, engine="keras", **kwargs):
    from .bind import bind
    return bind(raw, stages(raw, base, **kwargs), engine=engine)
