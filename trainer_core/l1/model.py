"""Eager L1 R1 reference and same-contract device kernel variants."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .architecture import (
    ADAPTER, BANKS, CONTEXT, DENSE_FFN, EXPERT_FFN, EXPERTS, FEATURES, FILTER_TAPS,
    HASH_SALTS, HEAD, KV_HEADS, LETTERS, ORDERS, PASSES, Q_HEADS, RMS_EPS, ROPE_THETA,
    ROW_WIDTH, R1Architecture, SITES, STEMS, TOP_K, VOCAB, WIDTH,
)

U32 = 0xFFFFFFFF


def rms(x):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=RMS_EPS)


def linear(out, source=WIDTH, std=.02):
    layer = nn.Linear(source, out, bias=False)
    nn.init.normal_(layer.weight, std=std)
    return layer


def norm(x, weight):
    return rms(x) * weight


def rotate(x, cos, sin):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)


def histories(segment, pos):
    length = segment.size(1)
    t = torch.arange(length, device=segment.device)
    same = segment[:, :, None].eq(segment[:, None, :])
    causal = (t[:, None] >= t[None, :]) & same & (segment[:, :, None] >= 0)
    causal |= (segment[:, :, None] < 0) & (t[:, None] == t[None, :])
    frequency = ROPE_THETA ** (-torch.arange(0, HEAD, 2, device=segment.device).float() / HEAD)
    angle = pos[:, None, :, None] * frequency
    return causal[:, None], angle.cos(), angle.sin()


def ngram_keys(ids, pos):
    """Unsigned 32-bit ordered FNV-style hashing. Exact first bank."""
    previous = [F.pad(ids, (step, 0))[:, :ids.size(1)] for step in (1, 2, 3)]
    keys = [previous[0] * VOCAB + ids]
    offset = BANKS[0]
    for index, (salt, size) in enumerate(zip(HASH_SALTS, BANKS[1:])):
        order = ORDERS[index + 1]
        h = torch.full_like(ids, salt)
        for term in [*reversed(previous[:order - 1]), ids]:
            h = ((h ^ term) * 16777619) & U32
        keys.append((h & (size - 1)) + offset)
        offset += size
    orders = pos.new_tensor(ORDERS)
    return torch.stack(keys, dim=-1), pos.unsqueeze(-1) >= orders - 1


class Engram(nn.Module):
    def __init__(self):
        super().__init__()
        self.rows = nn.Embedding(sum(BANKS), ROW_WIDTH, sparse=True)
        nn.init.normal_(self.rows.weight, std=.02)
        self.filter = nn.Parameter(torch.zeros(FILTER_TAPS, FEATURES))
        self.key = linear(WIDTH, FEATURES)
        self.value = linear(WIDTH, FEATURES, std=.003)

    def forward(self, x, ids, pos, qat=None, lowering=None):
        keys, present = ngram_keys(ids, pos)
        if lowering is not None:
            raw = lowering.lookup(self.rows, keys, present)
        else:
            active = present.flatten().nonzero().flatten()
            if qat is None:
                values = self.rows(keys.flatten()[active])
            else:
                values = qat.engram_rows(self.rows.weight, keys.flatten()[active])
            raw = values.new_zeros((keys.numel(), ROW_WIDTH)).index_copy(
                0, active, values).reshape(*ids.shape, FEATURES)
        features = raw
        for delay, taps in enumerate(self.filter):
            shifted = F.pad(raw, (0, 0, delay, 0))[:, :ids.size(1), :]
            shifted = shifted * (pos >= delay).unsqueeze(-1)
            features = features + shifted * taps
        features = features * present.repeat_interleave(ROW_WIDTH, dim=-1)
        if qat is None:
            key, value = self.key(features), self.value(features)
        else:
            key, value = qat.linear(self.key, features), qat.linear(self.value, features)
        gate = torch.sigmoid((rms(x) * rms(key)).sum(-1, keepdim=True) / math.sqrt(WIDTH))
        return x + gate * value.float()


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = linear(WIDTH)
        self.k = linear(KV_HEADS * HEAD)
        self.v = linear(KV_HEADS * HEAD)
        self.o = linear(WIDTH, std=.02 / math.sqrt(39))

    def forward(self, z, geometry, kv=None, gqa=False, qat=None, rotation=rotate):
        mask, cos, sin = geometry
        def heads(x):
            return x.unflatten(-1, (-1, HEAD)).transpose(1, 2)
        def project(layer, x):
            if qat is None:
                return layer(x)
            return qat.linear(layer, x, rotary=layer is self.q or layer is self.k)
        q = rotation(heads(project(self.q, z)), cos, sin)
        if qat is not None:
            q = qat.encode_q(q)
        if kv is None:
            k = rotation(heads(project(self.k, z)), cos, sin)
            v = heads(project(self.v, z))
            if qat is not None:
                k, v = qat.encode_kv(k), qat.encode_kv(v)
            kv = k, v
        k, v = kv
        if gqa:
            read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            read = F.scaled_dot_product_attention(
                q, k.repeat_interleave(Q_HEADS // KV_HEADS, dim=1), v.repeat_interleave(Q_HEADS // KV_HEADS, dim=1), attn_mask=mask,
            )
        flat = read.transpose(1, 2).flatten(-2)
        if qat is None:
            return self.o(flat).float(), kv
        return qat.linear(self.o, flat).float(), kv


class SwiGLU(nn.Module):
    def __init__(self, hidden, down_std=.02 / math.sqrt(39)):
        super().__init__()
        self.gate = linear(hidden)
        self.up = linear(hidden)
        self.down = linear(WIDTH, hidden, down_std)

    def forward(self, x, qat=None):
        if qat is None:
            return self.down(F.silu(self.gate(x)) * self.up(x)).float()
        return qat.linear(self.down, F.silu(qat.linear(self.gate, x))
                          * qat.linear(self.up, x)).float()


def reference_experts(gate_in, up_in, expert, gate, up, down, qat=None):
    if not expert.numel():
        return gate_in
    if qat is not None:
        gate, up, down = map(qat.weight, (gate, up, down))
        gate_in, up_in = qat.activate(gate_in), qat.activate(up_in)
    counts = torch.bincount(expert, minlength=EXPERTS).tolist()
    order = expert.argsort(stable=True)
    results = []
    for indices, g_weight, u_weight, d_weight in zip(
        order.split(counts), gate.unbind(), up.unbind(), down.unbind(),
    ):
        if indices.numel():
            g = F.linear(gate_in[indices], g_weight)
            u = F.linear(up_in[indices], u_weight)
            hidden = F.silu(g) * u
            results.append(F.linear(qat.activate(hidden) if qat is not None else hidden, d_weight))
    output = gate_in.new_zeros(gate_in.shape)
    return output.index_copy(0, order, torch.cat(results).float())


def grouped_experts(gate_in, up_in, expert, gate, up, down, qat=None):
    """Sorted dropless groups. Shrink the zero-count work using the same offsets."""
    if qat is not None:
        gate, up, down = map(qat.weight, (gate, up, down))
        gate_in, up_in = qat.activate(gate_in), qat.activate(up_in)
    order = expert.argsort(stable=True)
    counts = (expert[:, None] == torch.arange(EXPERTS, device=expert.device)).sum(0)
    offsets = counts.cumsum(0).to(torch.int32)
    dtype = torch.get_autocast_dtype("cuda")
    def multiply(inputs, weights):
        return torch._grouped_mm(inputs.to(dtype), weights.to(dtype).transpose(1, 2), offs=offsets)
    g, u = multiply(gate_in[order], gate), multiply(up_in[order], up)
    hidden = F.silu(g) * u
    values = multiply(qat.activate(hidden) if qat is not None else hidden, down.float())
    return gate_in.new_zeros(gate_in.shape).index_copy(0, order, values.float())


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.router = linear(EXPERTS)
        self.gate = nn.Parameter(torch.empty(EXPERTS, EXPERT_FFN, WIDTH))
        self.up = nn.Parameter(torch.empty_like(self.gate))
        self.down = nn.Parameter(torch.empty_like(self.gate))
        for p, std in ((self.gate, .02), (self.up, .02), (self.down, .02 / math.sqrt(39))):
            nn.init.normal_(p, std=std)
        self.adapters = nn.ModuleList([
            nn.Sequential(linear(ADAPTER), linear(WIDTH, ADAPTER, std=.001)) for _ in range(PASSES - 1)
        ])


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.ffn = SwiGLU(DENSE_FFN)


class R1(nn.Module):
    def __init__(self, refinement=128, *, gqa=False, grouped=False, qat=None, backend="torch"):
        super().__init__()
        self.gqa, self.grouped, self.qat = gqa, grouped, qat
        if backend not in ("torch", "ada", "ada-tiled") or (backend != "torch" and not grouped):
            raise ValueError("Ada training requires a grouped R1 and a supported backend")
        self.backend = backend
        self.program = R1Architecture(refinement)
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        nn.init.normal_(self.embedding.weight, std=.02)
        self.dense = nn.ModuleList([Dense() for _ in range(STEMS + 1)])
        self.core = nn.ModuleList([Core() for _ in LETTERS])
        self.wide = SwiGLU(refinement, .003)
        self.engram = Engram()
        self.attention_gain = nn.Parameter(torch.ones(len(self.program.visits), WIDTH))
        self.ffn_gain = nn.Parameter(torch.ones(len(self.program.visits), WIDTH))
        self.reread_gain = nn.Parameter(torch.ones(len(self.program.rereads), WIDTH))
        self.final_gain = nn.Parameter(torch.ones(WIDTH))
        self.register_buffer("route_ema", torch.full((SITES, EXPERTS), 1 / EXPERTS))
        self.register_buffer("route_offset", torch.zeros(SITES, EXPERTS))

    def dense_visit(self, x, dense, site, geometry, qat=None, rotation=rotate):
        read, _ = dense.attention(norm(x, self.attention_gain[site]), geometry,
                                  gqa=self.gqa, qat=qat, rotation=rotation)
        x = x + read
        return x + dense.ffn(norm(x, self.ffn_gain[site]), qat=qat)

    def forward(self, ids, segment, pos):
        return self._run(ids, segment, pos)

    def _run(self, ids, segment, pos, lowering=None):
        """Share the visit and weight graph with an optional static inference lowering."""
        if lowering is not None and (self.training or self.qat is not None or self.backend != "torch"):
            raise ValueError("static inference requires an eval-mode FP torch model")
        geometry = histories(segment, pos)
        live = (segment >= 0).flatten().nonzero().flatten() if lowering is None else None
        # The accelerator specializes fixed training rows only. Keep inference,
        # CPU execution, non-BF16 autocast and short test geometries portable.
        fast = (self.backend != "torch" and ids.is_cuda and ids.shape[1] == CONTEXT
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and live.numel() > 0)
        rotation = rotate
        if fast:
            from .ada import Rotate, routed_change
            rotation = Rotate.apply
            casts = {}  # Scope to this forward. No cross-update BF16 snapshots.
        all_live = fast and live.numel() == segment.numel()
        full_rows = all_live or lowering is not None
        qat = self.qat.forward_scope() if self.qat is not None else None
        if qat is None:
            embedded = self.embedding(ids)
        else:
            embedded = qat.embed(self.embedding.weight, ids)
        x = embedded
        for i, stem in enumerate(self.program.visits[:STEMS]):
            x = self.dense_visit(x, self.dense[i], stem.history, geometry, qat, rotation)
            if stem.inject_engram:
                x = self.engram(x, ids, pos, qat=qat, lowering=lowering)
        loads, pairs = [], []
        for op in self.program.core:
            visit, site = op.pass_index, op.route_site
            core = self.core[op.letter]
            read, kv = core.attention(norm(x, self.attention_gain[op.history]), geometry,
                                      gqa=self.gqa, qat=qat, rotation=rotation)
            x = x + read
            if op.reads == 2:
                read, _ = core.attention(norm(x, self.reread_gain[visit]), geometry,
                                         kv=kv, gqa=self.gqa, qat=qat, rotation=rotation)
                x = x + read
            tokens = x.flatten(0, 1)
            z = norm(tokens if full_rows else tokens[live], self.ffn_gain[op.history])
            with torch.autocast(device_type=x.device.type, enabled=False):
                if qat is None:
                    score = core.router(z).sigmoid()
                else:
                    score = qat.route(core.router, z).sigmoid()
            ranked = score.detach() + self.route_offset[site]
            if lowering is not None:
                expert = lowering.select(ranked)
            else:
                expert = ranked.argsort(dim=-1, descending=True, stable=True)[:, :TOP_K]
            mix = score.gather(1, expert)
            mix = mix / mix.sum(1, keepdim=True).clamp_min(1e-9)
            u1 = rms(z + self.wide(z, qat=qat))
            u2 = rms(u1 + self.wide(u1, qat=qat))
            routes = expert.flatten()
            if lowering is not None:
                change, counts, ids_at_site = lowering.route(core, u1, u2, expert, mix, segment)
                pairs.append(ids_at_site)
            elif fast:
                change, counts = routed_change(
                    u1, u2, routes, core.gate, core.up, core.down, mix, casts,
                    tiled=self.backend == "ada-tiled", qat=qat,
                )
            else:
                execute = grouped_experts if self.grouped else reference_experts
                outputs = execute(u1.repeat_interleave(2, 0), u2.repeat_interleave(2, 0), routes,
                                  core.gate, core.up, core.down, qat=qat)
                change = (outputs.reshape(-1, 2, WIDTH) * mix.unsqueeze(-1)).sum(1)
                counts = (routes[:, None] == torch.arange(EXPERTS, device=x.device)).sum(0)
            if op.adapter is not None:
                if qat is None:
                    change = change + core.adapters[op.adapter](z).float()
                else:
                    adapter = core.adapters[op.adapter]
                    change = change + qat.project_adapter(adapter[0], adapter[1], z).float()
            if lowering is not None:
                branch = change.masked_fill((segment < 0).reshape(-1, 1), 0)
            else:
                branch = change if all_live else x.new_zeros((segment.numel(), WIDTH)).index_copy(0, live, change)
            x = x + branch.reshape_as(x)
            loads.append(counts)
        x = self.dense_visit(x, self.dense[-1], self.program.visits[-1].history, geometry, qat, rotation)
        final = norm(x, self.final_gain)
        if qat is None:
            logits = F.linear(final, self.embedding.weight).float()
            if lowering is not None:
                return logits, torch.stack(loads), torch.stack(pairs)
            return logits, torch.stack(loads)
        return qat.readout(self.embedding.weight, final).float(), torch.stack(loads)

    @torch.no_grad()
    def balance(self, loads):
        self.route_ema.lerp_(loads / loads.sum(-1, keepdim=True), .1)
        self.route_offset.add_((1 / EXPERTS - self.route_ema).sign(), alpha=.001)
        self.route_offset.sub_(self.route_offset.mean(-1, keepdim=True)).clamp_(-.1, .1)
