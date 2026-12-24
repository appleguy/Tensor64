"""Eager L1 R1 reference and same-contract device kernel variants."""
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from . import recipe_flags as RF

WIDTH, HEAD = 512, 64
# vexp (expert-granularity study, Claude Opus 5.5, 12-15): experts per letter, expert hidden width and
# experts picked per token come from the environment; defaults are the production 29 x 512, top-2.
EXPERTS = int(os.environ.get("T64_EXPERTS", "29"))
EXPERT_HIDDEN = int(os.environ.get("T64_EXPERT_HIDDEN", "512"))
TOPK = int(os.environ.get("T64_TOPK", "2"))
PRODUCTION_MOE = (EXPERTS, EXPERT_HIDDEN, TOPK) == (29, 512, 2)
# Normalized top-k mixing shrinks the routed output by sqrt(2/k * H/512) at init when experts are sliced;
# this fixed gain keeps the routed change at the production scale (1.0 for 29 x 512 top-2).
MOE_GAIN = ((TOPK / 2) * (512 / EXPERT_HIDDEN)) ** 0.5
# vctx: training row width from T64_CONTEXT (default 128 = the production geometry).
CONTEXT = int(os.environ.get("T64_CONTEXT", "128"))
assert CONTEXT in (96, 128, 256, 512), CONTEXT
# N1: width of the shared SwiGLU FFN that each core layer runs in parallel with its routed experts. 0 = off.
SHARED_FFN = int(os.environ.get("T64_SHARED_FFN", "0"))
assert SHARED_FFN >= 0 and SHARED_FFN % 64 == 0, SHARED_FFN
# Expert-shape screen (tensor64-ml 12-17): std = silu(G u1)*(U u2) then D; relu2 = relu(G u2)^2 then D (no U);
# sharedup = silu(G u1)*(Us u2) then D, with one Us (H x 512) per core layer shared by its experts.
EXPERT_FORM = os.environ.get("T64_EXPERT_FORM", "std")
assert EXPERT_FORM in ("std", "relu2", "sharedup", "hybrid", "hybridpass"), EXPERT_FORM
HYBRID_SHARED = int(os.environ.get("T64_HYBRID_SHARED", "48"))  # hybrid: private U width = EXPERT_HIDDEN - this; Us width = this
if EXPERT_FORM != "std":
    # One fixed gain per form (probe: expert-shape/gain_probe.py) so the routed change RMS at init matches 128 x 112 std top-8.
    MOE_GAIN = float(os.environ["T64_EXPERT_GAIN"])
# N1x options, all default-off (T64_PASSES=3, T64_KEEP=0, T64_HIST unset reproduce the previous model exactly).
# PASSES: recurrent core passes (each with its own adapters, gains, offsets, histories). KEEP=m: the top m experts of pass 1 stay selected in
# later passes (scores recomputed, remaining k-m chosen fresh; excludes HOLD). HIST: window per core visit, e.g. "b1=512,d2=512,e3=128,*=64"
# (letter A-E + pass 1..; '*' = default; 0/absent = full row); needs T64_CONTEXT >= the largest window; stems and coda use DENSE_WINDOW.
PASSES = int(os.environ.get("T64_PASSES", "3"))
assert PASSES in (3, 4), PASSES
SITES = 5 * PASSES
KEEP = int(os.environ.get("T64_KEEP", "0"))
HIST_SPEC = os.environ.get("T64_HIST", "")
DENSE_WINDOW = int(os.environ.get("T64_DENSE_WINDOW", "128"))
def _parse_hist(spec):
    if not spec:
        return None
    w = {}; default = 0
    for part in spec.split(","):
        k, v = part.split("="); k = k.strip().lower()
        if k == "*": default = int(v)
        else:
            assert k[0] in "abcde" and 1 <= int(k[1:]) <= PASSES, k
            w[5 * (int(k[1:]) - 1) + "abcde".index(k[0])] = int(v)
    return tuple(w.get(s, default) for s in range(SITES))
HIST = _parse_hist(HIST_SPEC)
BANKS = (1 << 22,) + (1 << RF.ENGRAM_O3_BITS,) * 3 + (1 << RF.ENGRAM_O4_BITS,) * 4
HASH_SALTS = (0x47B55D71, 0xAE613E3B, 0x735A2D39, 0xE214C617, 0x236A71CD, 0xBBEF930D, 0x3107FAB9)
U32 = 0xFFFFFFFF
# N1: route from the layer input (pre-attention norm) so expert fetches can start before attention ends.
TILE = int(os.environ.get("T64_TILE", "0"))  # rows per tile of the batched expert kernel; 0 = the old path
_PREGATE = os.environ.get("T64_PREGATE", "0")
assert _PREGATE in ("0", "1"), _PREGATE
PREGATE = _PREGATE == "1"
_IN16 = os.environ.get("T64_ROUTER_IN16", "0")
assert _IN16 in ("0", "1"), _IN16
ROUTER_IN16 = _IN16 == "1"
HOLD = os.environ.get("T64_HOLD", "0") == "1"
ROUTER_QBITS = int(os.environ.get("T64_ROUTER_QBITS", "0"))  # scoring only: 8 or 4 fake-quantised router weights
# QAT on the fast expert kernel (opus-peer 12-18), default off. T64_QAT_TILE=1 lets --qat run with T64_TILE=1 (ragged) and the
# hybrid/hybridpass/sharedup forms: the expert stacks gate/up/down and the Us matrix are W4 fake-quantised per matrix (qat.py grid);
# the kernel computes with the W4 values and accumulates its weight gradient into the fp32 masters (straight-through estimator).
# Expert-path activations are not fake-quantised on this path, so it accepts only weight-only QAT modes (w4).
_QAT_TILE = os.environ.get("T64_QAT_TILE", "0")
assert _QAT_TILE in ("0", "1"), _QAT_TILE
QAT_TILE = _QAT_TILE == "1"


class _Round16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        # RSP router input: per token S = 32767 / max|z|, x_q = round(z * S); the dot uses x_q / S.
        z = z.float()
        s = 32767.0 / z.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        v = z * s  # RSP rounds half away from zero (sc64), not half-to-even
        return torch.sign(v) * torch.floor(v.abs() + 0.5) / s

    @staticmethod
    def backward(ctx, grad):
        return grad


def router_in16(z):
    return _Round16.apply(z)
FUSED_ATTN = os.environ.get("T64_FUSED_ATTN", "1") == "1"
# QK-norm (OLMo 2, Gemma 3, Qwen3): RMSNorm with a learned per-channel gain over each head (64) on q and k, before rotary.
# T64_QK_NORM=1 adds two (HEAD,) gains per Attention (AdamW, no decay) and needs the eager path (T64_FUSED_ATTN=0). Default 0 = today's graph and parameters.
_QK_NORM = os.environ.get("T64_QK_NORM", "0")
assert _QK_NORM in ("0", "1"), _QK_NORM
QK_NORM = _QK_NORM == "1"
assert not (QK_NORM and os.environ.get("T64_FUSED_ATTN", "1") == "1"), "T64_QK_NORM=1 needs T64_FUSED_ATTN=0"


def _rms(x):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-5)


def _norm(x, weight):
    return _rms(x) * weight


_rms_c = torch.compile(_rms, dynamic=True)
_norm_c = torch.compile(_norm, dynamic=True)


def _add_norm(x, d, weight):
    y = x + d
    return y, _norm(y, weight).to(torch.bfloat16)


def _norm_bf(x, weight):
    return _norm(x, weight).to(torch.bfloat16)


_norm_bf_c = torch.compile(_norm_bf, dynamic=True)


def _bf_ok(x):
    return x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16


def _norm_dual(x, weight):
    y = _norm(x, weight)
    return y, y.to(torch.bfloat16)


_norm_dual_c = torch.compile(_norm_dual, dynamic=True)


def norm_dual(x, weight):
    """fp32 copy for router/residual math plus a bf16 copy for autocast linears, from one kernel."""
    if _bf_ok(x):
        return _norm_dual_c(x, weight)
    y = norm(x, weight)
    return y, y


def norm_in(x, weight):
    """Norm feeding bf16 autocast linears: emit bf16 once instead of a cast per consumer."""
    return _norm_bf_c(x, weight) if _bf_ok(x) else norm(x, weight)


_add_norm_c = torch.compile(_add_norm, dynamic=True)


def add_norm(x, d, weight):
    if _bf_ok(x):
        return _add_norm_c(x, d, weight)
    y = x + d
    return y, norm(y, weight)


def rms(x):
    return _rms_c(x) if x.is_cuda else _rms(x)


def linear(out, source=WIDTH, std=.02):
    layer = nn.Linear(source, out, bias=False)
    nn.init.normal_(layer.weight, std=std)
    return layer


def norm(x, weight):
    return _norm_c(x, weight) if x.is_cuda else _norm(x, weight)


def rotate(x, cos, sin):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)


def histories(segment, pos):
    length = segment.size(1)
    t = torch.arange(length, device=segment.device)
    same = segment[:, :, None].eq(segment[:, None, :])
    causal = (t[:, None] >= t[None, :]) & same & (segment[:, :, None] >= 0)
    causal |= (segment[:, :, None] < 0) & (t[:, None] == t[None, :])
    frequency = 10000 ** (-torch.arange(0, HEAD, 2, device=segment.device).float() / HEAD)
    angle = pos[:, None, :, None] * frequency
    return causal[:, None], angle.cos(), angle.sin()


def ngram_keys(ids, pos):
    """Unsigned 32-bit ordered FNV-style hashing. Exact first bank."""
    previous = [F.pad(ids, (step, 0))[:, :ids.size(1)] for step in (1, 2, 3)]
    keys = [previous[0] * 2048 + ids]
    offset = BANKS[0]
    for index, (salt, size) in enumerate(zip(HASH_SALTS, BANKS[1:])):
        order = 3 if index < 3 else 4
        h = torch.full_like(ids, salt)
        for term in [*reversed(previous[:order - 1]), ids]:
            h = ((h ^ term) * 16777619) & U32
        keys.append((h & (size - 1)) + offset)
        offset += size
    orders = pos.new_tensor((2, 3, 3, 3, 4, 4, 4, 4))
    return torch.stack(keys, dim=-1), pos.unsqueeze(-1) >= orders - 1


class HostRows(nn.Embedding):
    """The memory table kept in host RAM. `master` is the whole table; `weight` holds only the rows of one update."""

    def hostify(self, capacity):
        self.master = self.weight.detach()
        self.weight = nn.Parameter(self.master.new_zeros(capacity, self.master.size(1)))
        self.ids = self.host_ids = self.miss = None

    @torch.no_grad()
    def lock(self, keys):
        """Load these rows (sorted, distinct) for the next update."""
        if keys.numel() > len(self.weight):
            raise ValueError(f"update touches {keys.numel()} rows: raise T64_ENGRAM_HOST_ROWS above {len(self.weight)}")
        self.ids, self.host_ids = keys, keys.cpu()
        self.miss = torch.zeros((), dtype=torch.bool, device=keys.device)
        self.weight[:len(keys)] = self.master.index_select(0, self.host_ids).to(self.weight.device)

    def locate(self, keys):
        """(table, rows) from which to read these global keys."""
        if self.ids is None:
            if torch.is_grad_enabled():
                raise RuntimeError("host table: call prepare(batch) on the row optimizer before a training forward")
            table = self.master.index_select(0, keys.cpu()).to(keys.device)
            return table, torch.arange(len(keys), device=keys.device)
        at = torch.searchsorted(self.ids, keys).clamp_(max=len(self.ids) - 1)
        self.miss |= (self.ids[at] != keys).any()
        return self.weight, at

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        destination[prefix + "weight"] = self.master

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, errors):
        key = prefix + "weight"
        if key not in state_dict:
            missing_keys.append(key)
        elif state_dict[key].shape != self.master.shape:
            errors.append(f"{key}: checkpoint {tuple(state_dict[key].shape)}, table {tuple(self.master.shape)}")
        else:
            self.master.copy_(state_dict[key])


class Engram(nn.Module):
    def __init__(self):
        super().__init__()
        # A row holds `width` values for the first read, then (T64_ENGRAM_SITE2=own) 32 more for the second.
        width = self.width = RF.ENGRAM_WIDTH
        stored = width + (32 if RF.ENGRAM_SITE2 == "own" else 0)
        table = HostRows if RF.ENGRAM_HOST else nn.Embedding
        self.rows = table(sum(BANKS), stored, sparse=True)
        nn.init.normal_(self.rows.weight, std=.02)
        if RF.ENGRAM_HOST:
            self.rows.hostify(RF.ENGRAM_HOST_ROWS)
        self.filter = nn.Parameter(torch.zeros(4, 8 * width))
        self.key = linear(WIDTH, 8 * width)
        self.value = linear(WIDTH, 8 * width, std=.003)

    def forward(self, x, ids, pos, qat=None):
        keys, present = ngram_keys(ids, pos)
        active = present.flatten().nonzero().flatten()
        wanted = keys.flatten()[active]
        table = self.rows.weight
        if RF.ENGRAM_HOST:
            table, wanted = self.rows.locate(wanted)
        if qat is None:
            values = F.embedding(wanted, table, sparse=True)
        else:
            values = qat.engram_rows(table, wanted)
        width, stored = self.width, self.rows.weight.shape[1]
        raw = values.new_zeros((keys.numel(), stored)).index_copy(0, active, values).reshape(*ids.shape, 8 * stored)
        if stored != width:
            raw, far = (part.flatten(-2) for part in raw.unflatten(-1, (8, stored)).split((width, stored - width), dim=-1))

        def mix(raw, filt, size):
            features = raw
            for delay, taps in enumerate(filt):
                shifted = F.pad(raw, (0, 0, delay, 0))[:, :ids.size(1), :]
                shifted = shifted * (pos >= delay).unsqueeze(-1)
                features = features + shifted * taps
            return features * present.repeat_interleave(size, dim=-1)

        features = mix(raw, self.filter, width)
        if qat is None:
            key, value = self.key(features), self.value(features)
        else:
            key, value = qat.linear(self.key, features), qat.linear(self.value, features)
        gate = torch.sigmoid((rms(x) * rms(key)).sum(-1, keepdim=True) / math.sqrt(WIDTH))
        x = x + gate * value.float()
        if not RF.ENGRAM_SITE2:
            return x
        if stored == width:  # reuse: the second site reads the same features
            return x, features
        # own rows are 32 wide per bank and share the taps of the first 32 places of each bank
        taps = self.filter if width == 32 else self.filter.unflatten(-1, (8, width))[..., :32].flatten(-2)
        return x, mix(far, taps, 32)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = linear(WIDTH)
        self.k = linear(4 * HEAD)
        self.v = linear(4 * HEAD)
        self.o = linear(WIDTH, std=.02 / math.sqrt(39))
        if QK_NORM:
            self.q_norm = nn.Parameter(torch.ones(HEAD))
            self.k_norm = nn.Parameter(torch.ones(HEAD))

    def _qk_norm(self, x, gain):
        # x [B, H, T, HEAD]; fp32 statistics, result in x.dtype
        return F.rms_norm(x.float(), (HEAD,), gain.float(), 1e-6).to(x.dtype)

    def forward(self, z, geometry, kv=None, gqa=False, qat=None, rotation=rotate):
        if gqa and len(geometry) == 4:
            return self._fused(z, geometry, kv, qat)
        mask, cos, sin = geometry
        def heads(x):
            return x.unflatten(-1, (-1, HEAD)).transpose(1, 2)
        def project(layer, x):
            if qat is None:
                return layer(x)
            return qat.linear(layer, x, rotary=layer is self.q or layer is self.k)
        q = heads(project(self.q, z))
        if QK_NORM:
            q = self._qk_norm(q, self.q_norm)
        q = rotation(q, cos, sin)
        if qat is not None:
            q = qat.encode_q(q)
        if kv is None:
            k = heads(project(self.k, z))
            if QK_NORM:
                k = self._qk_norm(k, self.k_norm)
            k = rotation(k, cos, sin)
            v = heads(project(self.v, z))
            if qat is not None:
                k, v = qat.encode_kv(k), qat.encode_kv(v)
            kv = k, v
        k, v = kv
        if gqa:
            read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            read = F.scaled_dot_product_attention(
                q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask,
            )
        flat = read.transpose(1, 2).flatten(-2)
        if qat is None:
            return self.o(flat).float(), kv
        return qat.linear(self.o, flat).float(), kv

    def _fused(self, z, geometry, kv, qat):
        # v18: rotary, q/k/v fake-quant, segment mask, softmax and head layout in one
        # Triton kernel each way. kv is the pre-rotary projection pair here.
        from .attn import fused_attention
        _, cos, sin, seg = geometry
        def project(layer, x):
            if qat is None:
                return layer(x)
            return qat.linear(layer, x, rotary=layer is self.q or layer is self.k)
        if kv is None:
            kv = project(self.k, z), project(self.v, z)
        flat = fused_attention(project(self.q, z), *kv, cos, sin, seg, qat is not None and qat.kv)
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
    assert EXPERT_FORM == "std" or qat is None or (QAT_TILE and not qat.act)
    up = gate if up is None else up
    counts = torch.bincount(expert, minlength=EXPERTS).tolist()
    order = expert.argsort(stable=True)
    results = []
    for indices, g_weight, u_weight, d_weight in zip(
        order.split(counts), gate.unbind(), up.unbind(), down.unbind(),
    ):
        if indices.numel():
            g = F.linear(gate_in[indices], g_weight)
            if EXPERT_FORM == "relu2":
                hidden = F.relu(F.linear(up_in[indices], g_weight)) ** 2
            elif EXPERT_FORM == "sharedup":
                hidden = F.silu(g) * up_in[indices]
            elif EXPERT_FORM in ("hybrid", "hybridpass"):
                x = up_in[indices]
                hidden = F.silu(g) * torch.cat([F.linear(x[:, :WIDTH], u_weight), x[:, WIDTH:]], dim=-1)
            else:
                hidden = F.silu(g) * F.linear(up_in[indices], u_weight)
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
    assert EXPERT_FORM == "std" or qat is None or (QAT_TILE and not qat.act)
    if EXPERT_FORM == "relu2":
        hidden = F.relu(multiply(up_in[order], gate)) ** 2
    elif EXPERT_FORM in ("hybrid", "hybridpass"):  # up_in = [u2 | Us(u2)] per routed row
        ux = up_in[order]
        hidden = F.silu(multiply(gate_in[order], gate)) * torch.cat([multiply(ux[:, :WIDTH], up), ux[:, WIDTH:].to(dtype)], dim=-1)
    elif EXPERT_FORM == "sharedup":  # up_in is already Us(u2) per routed row
        hidden = F.silu(multiply(gate_in[order], gate)) * up_in[order].to(dtype)
    else:
        g, u = multiply(gate_in[order], gate), multiply(up_in[order], up)
        hidden = F.silu(g) * u
    values = multiply(qat.activate(hidden) if qat is not None else hidden, down.float())
    return gate_in.new_zeros(gate_in.shape).index_copy(0, order, values.float())


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.router = linear(EXPERTS)
        self.gate = nn.Parameter(torch.empty(EXPERTS, EXPERT_HIDDEN, WIDTH))
        self.up = (nn.Parameter(torch.empty_like(self.gate)) if EXPERT_FORM == "std" else
                   nn.Parameter(torch.empty(EXPERTS, EXPERT_HIDDEN - HYBRID_SHARED, WIDTH)) if EXPERT_FORM in ("hybrid", "hybridpass") else None)
        self.up_shared = (nn.Parameter(torch.empty(EXPERT_HIDDEN, WIDTH)) if EXPERT_FORM == "sharedup" else
                          nn.Parameter(torch.empty(HYBRID_SHARED, WIDTH)) if EXPERT_FORM == "hybrid" else
                          nn.Parameter(torch.empty(PASSES, HYBRID_SHARED, WIDTH)) if EXPERT_FORM == "hybridpass" else None)
        self.down = nn.Parameter(torch.empty(EXPERTS, WIDTH, EXPERT_HIDDEN))
        for p, std in ((self.gate, .02), (self.up, .02), (self.up_shared, .02), (self.down, .02 / math.sqrt(39))):
            if p is not None:
                nn.init.normal_(p, std=std)
        self.adapters = nn.ModuleList([
            nn.Sequential(linear(64), linear(WIDTH, 64, std=.001)) for _ in range(PASSES - 1)
        ])
        self.shared = SwiGLU(SHARED_FFN) if SHARED_FFN else None


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.ffn = SwiGLU(1152)


class R1(nn.Module):
    def __init__(self, refinement=128, *, gqa=False, grouped=False, qat=None, backend="torch"):
        super().__init__()
        self.gqa, self.grouped, self.qat = gqa, grouped, qat
        if backend not in ("torch", "ada", "ada-tiled") or (backend != "torch" and not grouped):
            raise ValueError("Ada training requires a grouped R1 and a supported backend")
        self.backend = backend
        if backend != "torch" and not PRODUCTION_MOE:
            raise ValueError("Ada kernels are specialized for 29 x 512 top-2 experts; use backend torch")
        self.embedding = nn.Embedding(2048, WIDTH)
        nn.init.normal_(self.embedding.weight, std=.02)
        self.dense = nn.ModuleList([Dense() for _ in range(3)])
        self.core = nn.ModuleList([Core() for _ in range(5)])
        self.wide = SwiGLU(refinement, .003)
        self.engram = Engram()
        self.attention_gain = nn.Parameter(torch.ones(SITES + 3, WIDTH))
        self.ffn_gain = nn.Parameter(torch.ones(SITES + 3, WIDTH))
        if RF.GAIN_INIT:
            with torch.no_grad():
                visits = torch.arange(SITES) // 5
                gains = RF.GAIN_FACTOR ** visits.float()
                self.attention_gain[2:2 + SITES] = gains[:, None]
                self.ffn_gain[2:2 + SITES] = gains[:, None]
        self.reread_gain = nn.Parameter(torch.ones(PASSES, WIDTH))
        self.final_gain = nn.Parameter(torch.ones(WIDTH))
        if RF.PASS_EMBED:
            self.pass_embed = nn.Parameter(torch.zeros(PASSES, WIDTH))
        if RF.PASS_BIAS:
            self.pass_bias = nn.Parameter(torch.zeros(PASSES - 1, 5, EXPERTS))
        self.register_buffer("route_ema", torch.full((SITES, EXPERTS), 1 / EXPERTS))
        self.register_buffer("route_offset", torch.zeros(SITES, EXPERTS))
        self.route_log = None  # set to [] to record expert ids / margin / entropy per visit (diagnostic, default off)
        self.keep_mass, self.keep_fwd = torch.zeros(SITES), 0  # KEEP diagnostics (plain attributes, not in the state dict)
        if RF.ENGRAM_SITE2:
            # Keep these after every other Muon matrix: dense optimizer state is indexed by parameter position.
            source = 8 * (RF.ENGRAM_WIDTH if RF.ENGRAM_SITE2 == "reuse" else 32)
            self.site2_key = linear(WIDTH, source)
            self.site2_value = linear(WIDTH, source)
            nn.init.zeros_(self.site2_value.weight)  # starts as no change at all
        if RF.PKM:  # last, so the other weights are initialised as before
            from .pkm import PKM
            self.pkm = PKM(WIDTH)

    def second_read(self, x, features, qat=None):
        if qat is None:
            key, value = self.site2_key(features), self.site2_value(features)
        else:
            key, value = qat.linear(self.site2_key, features), qat.linear(self.site2_value, features)
        gate = torch.sigmoid((rms(x) * rms(key)).sum(-1, keepdim=True) / math.sqrt(WIDTH))
        return x + gate * value.float()

    def dense_visit(self, x, dense, site, geometry, qat=None, rotation=rotate):
        read, _ = dense.attention(norm_in(x, self.attention_gain[site]), geometry,
                                  gqa=self.gqa, qat=qat, rotation=rotation)
        x, h = add_norm(x, read, self.ffn_gain[site])
        return x + dense.ffn(h, qat=qat)

    def forward(self, ids, segment, pos):
        geometry = histories(segment, pos)
        dense_geometry, site_geometry = geometry, None
        if HIST is not None:
            mask, cos, sin = geometry
            idx = torch.arange(segment.size(1), device=segment.device)
            dist = idx[:, None] - idx[None, :]
            cache = {}
            def window_geometry(w):
                if w not in cache:
                    cache[w] = geometry if (w <= 0 or w >= segment.size(1)) else (mask & (dist < w), cos, sin)
                return cache[w]
            dense_geometry = window_geometry(DENSE_WINDOW)
            site_geometry = [window_geometry(w) for w in HIST]
        live = (segment >= 0).flatten().nonzero().flatten()
        # The accelerator specializes fixed training rows only. Keep inference,
        # CPU execution, non-BF16 autocast and short test geometries portable.
        fast = (self.backend != "torch" and ids.is_cuda and ids.shape[1] == CONTEXT
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and live.numel() > 0)
        rotation = rotate
        if fast:
            from .ada import Rotate, routed_change
            rotation = Rotate.apply
            if FUSED_ATTN:
                geometry = (*geometry, segment.to(torch.int32).contiguous())
            casts = {}  # Scope to this forward. No cross-update BF16 snapshots.
        all_live = fast and live.numel() == segment.numel()
        qat = self.qat.forward_scope() if self.qat is not None else None
        if qat is None:
            embedded = self.embedding(ids)
        else:
            embedded = qat.embed(self.embedding.weight, ids)
        x = self.dense_visit(embedded, self.dense[0], 0, dense_geometry, qat, rotation)
        if RF.ENGRAM_SITE2:
            x, far = self.engram(x, ids, pos, qat=qat)
        else:
            x = self.engram(x, ids, pos, qat=qat)
        x = self.dense_visit(x, self.dense[1], 1, dense_geometry, qat, rotation)
        loads = [None] * SITES
        held = {}
        pass_logits = []
        assert not (HOLD and fast), "T64_HOLD needs the grouped/reference path"
        assert not (HIST is not None and fast), "T64_HIST needs the torch backend"
        assert not (KEEP and (HOLD or fast)), "T64_KEEP excludes HOLD and the fast path"
        assert not (RF.DS > 0 and HOLD), "T64_DS excludes HOLD"
        assert 0 <= KEEP < TOPK, KEEP
        for _outer in range(5 if HOLD else PASSES):
            for _inner in range(PASSES if HOLD else 5):
                visit, letter = (_inner, _outer) if HOLD else (_outer, _inner)
                core = self.core[letter]
                site = 5 * visit + letter
                if RF.ENGRAM_SITE2 and visit == 1 and letter == 0:  # before the second pass
                    x = self.second_read(x, far, qat)
                asks = RF.PKM and visit == 1 and letter == 0  # learned lookup: the query is the state after pass 1
                if asks:
                    asked = x
                    if not RF.PKM_LATE:
                        x = self.pkm(x, live)
                layer_in = x
                geometry = site_geometry[site] if site_geometry is not None else geometry
                read, kv = core.attention(norm_in(x, self.attention_gain[site + 2]), geometry,
                                          gqa=self.gqa, qat=qat, rotation=rotation)
                if letter == 4:
                    x, h = add_norm(x, read, self.reread_gain[visit])
                    read, _ = core.attention(h, geometry,
                                             kv=kv, gqa=self.gqa, qat=qat, rotation=rotation)
                x = x + read
                tokens = x.flatten(0, 1)
                z, z16 = norm_dual(tokens if all_live else tokens[live], self.ffn_gain[site + 2])
                if RF.PASS_EMBED:
                    pe = self.pass_embed[visit]
                    z = z + pe
                    z16 = z16 + pe.to(z16.dtype)
                zr = z
                if PREGATE:
                    pre = layer_in.flatten(0, 1)
                    zr = norm(pre if all_live else pre[live], self.attention_gain[site + 2])
                with torch.autocast(device_type=x.device.type, enabled=False):
                    if ROUTER_IN16:
                        zr = router_in16(zr)
                    if qat is None and ROUTER_QBITS:
                        from .qat import fake_w8, fake_w4
                        rw = fake_w8(core.router.weight) if ROUTER_QBITS == 8 else fake_w4(core.router.weight)
                        logit = F.linear(zr.float(), rw)
                    elif qat is None:
                        logit = core.router(zr)
                    else:
                        logit = qat.route(core.router, zr)
                    if RF.PASS_BIAS and visit:
                        logit = logit + self.pass_bias[visit - 1, letter].float()
                    score = logit.sigmoid()
                if HOLD and visit:
                    expert = held[letter]
                else:
                    sel = score.detach() + self.route_offset[site]
                    if KEEP and visit:
                        anchor = held[letter][:, :KEEP]
                        fresh = sel.scatter(1, anchor, float("-inf")).argsort(dim=-1, descending=True, stable=True)[:, :TOPK - KEEP]
                        expert = torch.cat([anchor, fresh], 1)
                    else:
                        expert = sel.argsort(dim=-1, descending=True, stable=True)[:, :TOPK]
                    if HOLD or (KEEP and not visit):
                        held[letter] = expert
                mix = score.gather(1, expert)
                if RF.ROUTER_TEMP != 1.0:
                    mix = mix.pow(RF.ROUTER_TEMP)
                if self.route_log is not None:
                    with torch.no_grad():
                        sc = score.detach().float(); p = sc / sc.sum(1, keepdim=True).clamp_min(1e-9)
                        tv = (sc + self.route_offset[site]).topk(TOPK + 1, dim=1).values
                        self.route_log.append((visit, letter, expert.detach().cpu(), (-(p * p.clamp_min(1e-12).log()).sum(1)).cpu(), (tv[:, TOPK - 1] - tv[:, TOPK]).cpu()))
                mix = mix / mix.sum(1, keepdim=True).clamp_min(1e-9)
                if KEEP:
                    if self.keep_mass.device != mix.device:
                        self.keep_mass = self.keep_mass.to(mix.device)
                    self.keep_mass[site] += mix.detach()[:, :KEEP].sum() / max(mix.size(0), 1)
                u1 = rms(z + self.wide(z16, qat=qat))
                u2 = rms(u1 + self.wide(u1, qat=qat))
                routes = expert.flatten()
                if fast:
                    assert EXPERT_FORM == "std"
                    change, counts = routed_change(
                        u1, u2, routes, core.gate, core.up, core.down, mix, casts,
                        tiled=self.backend == "ada-tiled", qat=qat,
                    )
                elif TILE and self.grouped:
                    assert (qat is None or (QAT_TILE and TILE == 1 and not qat.act)) and EXPERT_FORM in ("std", "hybrid", "hybridpass")
                    us_out = None
                    if EXPERT_FORM != "std":
                        us_src = core.up_shared if qat is None else qat.weight(core.up_shared)
                        us_out = F.linear(u2, us_src[visit] if EXPERT_FORM == "hybridpass" else us_src)
                    if TILE == 1:  # ragged Triton kernels; >1 = padded batched multiply with TILE rows per tile
                        from .ragged import ragged_experts
                        views = None if qat is None else tuple(map(qat.expert_view, (core.gate, core.up, core.down)))
                        change, counts = ragged_experts(u1, u2, us_out, expert, core.gate, core.up, core.down, mix, views)
                    else:
                        from .tiled import tiled_experts
                        change, counts = tiled_experts(u1, u2, us_out, expert, core.gate, core.up, core.down, mix, TILE)
                    if MOE_GAIN != 1.0:
                        change = change * MOE_GAIN
                else:
                    execute = grouped_experts if self.grouped else reference_experts
                    up_src = u2.repeat_interleave(TOPK, 0)
                    us_all = core.up_shared if qat is None or not QAT_TILE or core.up_shared is None else qat.weight(core.up_shared)
                    if EXPERT_FORM == "sharedup":
                        up_src = F.linear(u2, us_all).repeat_interleave(TOPK, 0)
                    elif EXPERT_FORM in ("hybrid", "hybridpass"):
                        us_w = us_all[visit] if EXPERT_FORM == "hybridpass" else us_all
                        up_src = torch.cat([u2, F.linear(u2, us_w)], dim=-1).repeat_interleave(TOPK, 0)
                    outputs = execute(u1.repeat_interleave(TOPK, 0), up_src, routes,
                                      core.gate, core.up, core.down, qat=qat)
                    change = (outputs.reshape(-1, TOPK, WIDTH) * mix.unsqueeze(-1)).sum(1)
                    if MOE_GAIN != 1.0:
                        change = change * MOE_GAIN
                    counts = (routes[:, None] == torch.arange(EXPERTS, device=x.device)).sum(0)
                if core.shared is not None:
                    change = change + core.shared(z16, qat=qat)
                if visit:
                    if qat is None:
                        change = change + core.adapters[visit - 1](z16).float()
                    else:
                        adapter = core.adapters[visit - 1]
                        change = change + qat.project_adapter(adapter[0], adapter[1], z16).float()
                if all_live:
                    x = x + change.reshape_as(x)
                else:
                    x = x.flatten(0, 1).index_add(0, live, change.to(x.dtype)).reshape_as(x)
                loads[site] = counts
                if asks and RF.PKM_LATE:  # values one core later: the same sum as adding them before the next core
                    x = self.pkm(asked, live, onto=x)
                if (RF.DS > 0 and self.training and not HOLD
                        and _inner == 4 and _outer < PASSES - 1):
                    state = norm(x, self.final_gain)
                    if qat is None:
                        pass_logits.append(F.linear(state, self.embedding.weight).float())
                    else:
                        logits_v = qat.readout(self.embedding.weight, state)
                        pass_logits.append(logits_v if logits_v.dtype == torch.bfloat16 else logits_v.float())
        self.keep_fwd += 1
        x = self.dense_visit(x, self.dense[2], SITES + 2, dense_geometry, qat, rotation)
        final = norm(x, self.final_gain)
        if qat is None:
            logits = F.linear(final, self.embedding.weight).float()
        else:
            logits = qat.readout(self.embedding.weight, final)
            # Training hands bf16 logits to the fused CE (upcast inside); eval keeps fp32 logits.
            logits = logits if self.training and logits.dtype == torch.bfloat16 else logits.float()
        if RF.DS > 0 and self.training and not HOLD:
            return logits, torch.stack(loads), pass_logits
        return logits, torch.stack(loads)

    @torch.no_grad()
    def balance(self, loads):
        if HOLD:  # statistics come from each layer's first visit only (sites 0..4)
            ema, off, ld = self.route_ema[:5], self.route_offset[:5], loads[:5]
            ema.lerp_(ld / ld.sum(-1, keepdim=True).clamp_min(1), .1)
            off.add_((1 / EXPERTS - ema).sign(), alpha=.001)
            off.sub_(off.mean(-1, keepdim=True)).clamp_(-RF.ROUTE_CLAMP, RF.ROUTE_CLAMP)
            return
        self.route_ema.lerp_(loads / loads.sum(-1, keepdim=True).clamp_min(1), .1)
        self.route_offset.add_((1 / EXPERTS - self.route_ema).sign(), alpha=.001)
        self.route_offset.sub_(self.route_offset.mean(-1, keepdim=True)).clamp_(-RF.ROUTE_CLAMP, RF.ROUTE_CLAMP)
