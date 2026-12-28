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
M1 = os.environ.get("T64_M1", "0") == "1"
P1 = os.environ.get("T64_P1", "0") == "1"
DENSE_ARCH = os.environ.get("T64_DENSE_ARCH", "")
SCALED_GQA = DENSE_ARCH in ("s1", "s3", "s4")
VOCAB = int(os.environ.get("T64_VOCAB_SIZE", "2048"))
if VOCAB != 2048 and (DENSE_ARCH != "s1" or VOCAB not in (4100, 16384)):
    raise ValueError("Alternate vocabularies require native S1 with 4100 or 16384 assigned IDs")
S1_REFINEMENT = os.environ.get("T64_S1_REFINEMENT", "")
COMPACT_KLM = S1_REFINEMENT in ("s5-lex32", "s6-deep32", "s5-kv4", "s5-channel", "s5-gdn2")
if COMPACT_KLM:
    if VOCAB != 4100 or RF.ENGRAM_WIDTH != 32:
        raise ValueError("S5/S6 require KLM 4K and 32 values per lexical row")
elif S1_REFINEMENT and (VOCAB == 2048 or S1_REFINEMENT not in ("lexical-v13", "block-attnres")):
    raise ValueError("Unknown or incompatible S1 refinement")
if not SCALED_GQA and DENSE_ARCH not in ("", "h1", "k1", "s2"):
    raise ValueError("Unknown T64_DENSE_ARCH")
P1_READ_SITES = (3, 7)
PASSES = int(os.environ.get("T64_PASSES", "3"))
assert PASSES in ((2, 3) if M1 else (3, 4)), PASSES
SITES = 10 if P1 else 5 * PASSES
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
BANKS = (1 << (17 if DENSE_ARCH else 22),) + (1 << RF.ENGRAM_O3_BITS,) * 3 + (1 << RF.ENGRAM_O4_BITS,) * 4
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
if P1 and (M1 or HOLD or KEEP or HIST or RF.PASS_EMBED or RF.PASS_BIAS
           or RF.ENGRAM_SITE2 or RF.DS or not RF.PKM or RF.PKM_BN):
    raise ValueError("P1 needs untied full-history depth and causal product-key memory")
if M1 and (HOLD or RF.PASS_EMBED or RF.ENGRAM_SITE2 or RF.PKM):
    raise ValueError("M1 requires pass-major order, its own pass embeddings and one lookup")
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
# T64_FLEX_ATTN=1 (tensor64-trainspeed 12-24): on CUDA the eager attention path runs torch FlexAttention with a
# document-causal block mask (fully masked 128x128 blocks are skipped) instead of SDPA's memory-efficient kernel with
# a dense [B, 8, T, T] float mask. Same mask, rotary and QK-norm math; the kernels differ, so results are close, not
# bit-identical. Default 0.
# T64_COMPILE_ATTN=1 (tensor64-trainspeed 12-24): on CUDA, without QAT, each eager attention call (projections,
# QK-norm, rotary, SDPA or Flex, output projection) runs as one torch.compile region, so the QK-norm and rotary
# elementwise chains become fused kernels. One graph serves every layer. Close, not bit-identical. Default 0.
_FLEX = os.environ.get("T64_FLEX_ATTN", "0")
assert _FLEX in ("0", "1"), _FLEX
FLEX_ATTN = _FLEX == "1"
_CATT = os.environ.get("T64_COMPILE_ATTN", "0")
assert _CATT in ("0", "1"), _CATT
COMPILE_ATTN = _CATT == "1"
_flex_compiled = None
_attn_compiled = None
_block_mask_compiled = None


def flex_attention(q, k, v, block_mask):
    global _flex_compiled
    if torch.compiler.is_compiling():  # already inside a compiled attention region
        from torch.nn.attention.flex_attention import flex_attention as fa
        return fa(q, k, v, block_mask=block_mask, enable_gqa=True)
    if _flex_compiled is None:
        from torch.nn.attention.flex_attention import flex_attention as fa
        _flex_compiled = torch.compile(fa, dynamic=False)
    return _flex_compiled(q, k, v, block_mask=block_mask, enable_gqa=True)


def flex_histories(segment, pos, window=0):
    """histories() with a FlexAttention BlockMask in place of the dense [B, 1, T, T] mask."""
    global _block_mask_compiled
    if _block_mask_compiled is None:  # eager create_block_mask costs ~4.5 ms per 32-row pass on the 4090
        from torch.nn.attention.flex_attention import create_block_mask
        _block_mask_compiled = torch.compile(create_block_mask, dynamic=False)
    seg = segment

    def document(b, h, q, kv):
        sq, sk = seg[b, q], seg[b, kv]
        causal = (q >= kv) & (sq == sk) & (sq >= 0)
        if window:
            causal = causal & (q - kv < window)
        return causal | ((sq < 0) & (q == kv))
    length = segment.size(1)
    block = _block_mask_compiled(document, segment.size(0), None, length, length, device=segment.device)
    frequency = 10000 ** (-torch.arange(0, HEAD, 2, device=segment.device).float() / HEAD)
    angle = pos[:, None, :, None] * frequency
    return block, angle.cos(), angle.sin()

# Head-wise gated attention (Qiu et al. 2025, arXiv 2505.06708): one sigmoid gate per query head, computed from the attention
# block's normalised input, multiplies that head's output before the o projection. T64_ATTN_GATE=head; unset = off (today's graph).
# T64_ATTN_GATE_START is required with it: "fresh" = the authors' init (normal std .02, as q; bias 0); "graft" = weights and bias 0
# (every gate 0.5) for loading a save that has no gate; the load doubles the o weights once (training/module.py).
_ATTN_GATE = os.environ.get("T64_ATTN_GATE", "")
assert _ATTN_GATE in ("", "head"), _ATTN_GATE
ATTN_GATE = _ATTN_GATE == "head"
ATTN_GATE_START = os.environ.get("T64_ATTN_GATE_START", "")
assert ATTN_GATE_START in (("fresh", "graft") if ATTN_GATE else ("",)), \
    f"T64_ATTN_GATE_START must be fresh or graft with T64_ATTN_GATE=head, and unset without it: {ATTN_GATE_START!r}"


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


def histories(segment, pos, window=0):
    length = segment.size(1)
    t = torch.arange(length, device=segment.device)
    same = segment[:, :, None].eq(segment[:, None, :])
    causal = (t[:, None] >= t[None, :]) & same & (segment[:, :, None] >= 0)
    if window:
        causal &= (t[:, None] - t[None, :]) < window
    causal |= (segment[:, :, None] < 0) & (t[:, None] == t[None, :])
    frequency = 10000 ** (-torch.arange(0, HEAD, 2, device=segment.device).float() / HEAD)
    angle = pos[:, None, :, None] * frequency
    return causal[:, None], angle.cos(), angle.sin()


def ngram_keys(ids, pos):
    """Ordered lexical keys. The original recipes use an exact first bank."""
    previous = [F.pad(ids, (step, 0))[:, :ids.size(1)] for step in (1, 2, 3)]
    pair = previous[0] * VOCAB + ids
    if DENSE_ARCH:
        # Encode the ordered pair before hashing into the smaller bank.
        pair = ((pair * 2654435769) & U32) >> 15
    keys = [pair]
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
        # Draw the original KLM table and projections before narrowing them.
        # This preserves the RNG stream for every shared transformer weight.
        initial = 64 if COMPACT_KLM else width
        stored = initial + (32 if RF.ENGRAM_SITE2 == "own" else 0)
        table = HostRows if RF.ENGRAM_HOST else nn.Embedding
        self.rows = table(sum(BANKS), stored, sparse=True)
        nn.init.normal_(self.rows.weight, std=.02)
        if RF.ENGRAM_HOST:
            self.rows.hostify(RF.ENGRAM_HOST_ROWS)
        self.filter = nn.Parameter(torch.zeros(4, 8 * width))
        self.key = linear(WIDTH, 8 * initial)
        self.value = linear(WIDTH, 8 * initial, std=.003)
        if COMPACT_KLM:
            self.rows = nn.Embedding.from_pretrained(
                self.rows.weight.detach()[:, :width].contiguous(), freeze=False, sparse=True)
            for layer in (self.key, self.value):
                columns = layer.weight.detach().view(WIDTH, 8, initial)[:, :, :width]
                layer.weight = nn.Parameter(columns.contiguous().view(WIDTH, 8 * width))
                layer.in_features = 8 * width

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
        if not RF.ENGRAM_SITE2 and S1_REFINEMENT != "lexical-v13":
            return x
        if stored == width:  # reuse: the second site reads the same features
            return x, features
        # own rows are 32 wide per bank and share the taps of the first 32 places of each bank
        taps = self.filter if width == 32 else self.filter.unflatten(-1, (8, width))[..., :32].flatten(-2)
        return x, mix(far, taps, 32)


class Attention(nn.Module):
    def __init__(self, kv_heads=4):
        super().__init__()
        self.q = linear(WIDTH)
        self.k = linear(kv_heads * HEAD)
        self.v = linear(kv_heads * HEAD)
        self.o = linear(WIDTH, std=.02 / math.sqrt(39))
        if QK_NORM:
            self.q_norm = nn.Parameter(torch.ones(HEAD))
            self.k_norm = nn.Parameter(torch.ones(HEAD))
        self.register_parameter("gate_weight", None)   # filled by R1 when T64_ATTN_GATE=head
        self.register_parameter("gate_bias", None)

    def add_gate(self):
        heads = self.q.out_features // HEAD
        self.gate_weight = nn.Parameter(torch.zeros(heads, WIDTH))
        self.gate_bias = nn.Parameter(torch.zeros(heads))
        if ATTN_GATE_START == "fresh":
            nn.init.normal_(self.gate_weight, std=.02)

    def _gate(self, flat, z, qat=None):
        # flat [B, T, heads * HEAD]; one scalar per head from z [B, T, WIDTH]; fp32 math, result in flat.dtype
        weight = self.gate_weight if qat is None else qat.weight(self.gate_weight)
        with torch.autocast(device_type=z.device.type, enabled=False):
            gate = torch.sigmoid(F.linear(z.float(), weight.float(), self.gate_bias.float()))
            if gate.shape[-1] == flat.shape[-1]:
                return (flat.float() * gate).to(flat.dtype)
            return (flat.float().unflatten(-1, (-1, HEAD)) * gate.unsqueeze(-1)).flatten(-2).to(flat.dtype)

    def _qk_norm(self, x, gain):
        # x [B, H, T, HEAD]; fp32 statistics, result in x.dtype
        return F.rms_norm(x.float(), (HEAD,), gain.float(), 1e-6).to(x.dtype)

    def forward(self, z, geometry, kv=None, gqa=False, qat=None, rotation=rotate):
        if gqa and len(geometry) == 4:
            return self._fused(z, geometry, kv, qat)
        if COMPILE_ATTN and qat is None and rotation is rotate and z.is_cuda:
            global _attn_compiled
            if _attn_compiled is None:
                _attn_compiled = torch.compile(_attention_region, dynamic=False)
            return _attn_compiled(self, z, geometry, kv, gqa)
        return self._eager(z, geometry, kv, gqa, qat, rotation)

    def _eager(self, z, geometry, kv, gqa, qat, rotation):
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
        return self._attend(q, k, v, z, mask, gqa, qat), kv

    def _attend(self, q, k, v, z, mask, gqa, qat=None):
        if FLEX_ATTN and not torch.is_tensor(mask):  # BlockMask from flex_histories
            read = flex_attention(q, k, v, mask)
        elif gqa:
            read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            read = F.scaled_dot_product_attention(
                q, k.repeat_interleave(q.size(1) // k.size(1), dim=1),
                v.repeat_interleave(q.size(1) // v.size(1), dim=1), attn_mask=mask,
            )
        flat = read.transpose(1, 2).flatten(-2)
        if self.gate_weight is not None:
            flat = self._gate(flat, z, qat)
        if qat is None:
            return self.o(flat).float()
        return qat.linear(self.o, flat).float()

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
        if self.gate_weight is not None:
            flat = self._gate(flat, z, qat)
        if qat is None:
            return self.o(flat).float(), kv
        return qat.linear(self.o, flat).float(), kv


def _attention_region(module, z, geometry, kv, gqa):
    return module._eager(z, geometry, kv, gqa, None, rotate)


# T64_ROUTE_ALL=1 (tensor64-trainspeed 12-24): the expert block runs on every position instead of gathering the live
# ones (segment >= 0) and scattering back with index_add. Dead positions (EOS inputs, ~19 of 32,768 per update) get
# their change multiplied by 0 (so no gradient reaches the router, experts, shared FFN or adapters from them) and
# their routes are taken out of the balance counts. Live rows see the same per-row math; close, not bit-identical,
# because GEMM algorithm choice and weight-gradient row grouping follow the row count. 4090 trace: the gather/scatter
# is 14 ms of 584 per update (tensor64-profiler GLUE-4090-20261224.md). Default 0.
_ROUTE_ALL = os.environ.get("T64_ROUTE_ALL", "0")
assert _ROUTE_ALL in ("0", "1"), _ROUTE_ALL
ROUTE_ALL = _ROUTE_ALL == "1"
# T64_COMPILE_ROUTE=1 (tensor64-trainspeed 12-24): the per-visit block from the FFN norm to the expert inputs (norm,
# PREGATE norm, router, sigmoid, top-k, mix, u1/u2 with the wide SwiGLU) runs as one torch.compile region; with
# T64_ROUTE_ALL its shapes are fixed. That block is 80 ms of 584 on the 4090, 60 ms of it glue in ~3,400 kernels
# (GLUE-4090-20261224.md). Close (inductor keeps fused intermediates in fp32). Default 0.
_CROUTE = os.environ.get("T64_COMPILE_ROUTE", "0")
assert _CROUTE in ("0", "1"), _CROUTE
COMPILE_ROUTE = _CROUTE == "1"
_route_compiled = None
_ROUTE_ANY_DEVICE = False  # tests only: allow the region off CUDA


def _route_region(router, wide, tokens, pre, ffn_gain, attention_gain, offset, bf=True):
    """Eager-equivalent of R1.forward's route block for the plain configuration (no QAT, HOLD, KEEP, pass embed or
    bias, router quantisation or temperature). bf: bf16 autocast on CUDA (norm_dual's bf16 copy), as _bf_ok."""
    z, z16 = _norm_dual(tokens, ffn_gain) if bf else (_norm(tokens, ffn_gain),) * 2
    zr = _norm(pre, attention_gain) if pre is not None else z
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        score = router(zr).sigmoid()
    expert = (score.detach() + offset).argsort(dim=-1, descending=True, stable=True)[:, :TOPK]
    mix = score.gather(1, expert)
    mix = mix / mix.sum(1, keepdim=True).clamp_min(1e-9)
    u1 = _rms(z + wide(z16))
    u2 = _rms(u1 + wide(u1))
    return z16, expert, mix, u1, u2


def route_region(router, wide, tokens, pre, ffn_gain, attention_gain, offset, static):
    global _route_compiled
    if _route_compiled is None:
        _route_compiled = torch.compile(_route_region, dynamic=not static)
    return _route_compiled(router, wide, tokens, pre, ffn_gain, attention_gain, offset, _bf_ok(tokens))


# T64_COMPILE_TAIL=1 (tensor64-trainspeed 12-24; needs T64_ROUTE_ALL): the visit's tail after the experts (MoE gain,
# shared FFN, pass adapter, dead-row mask, residual add) as one compiled region. Residual tail 13 ms + shared FFN and
# adapter glue ~7 ms on the 4090 (GLUE-4090-20261224.md). Close (fused intermediates stay fp32). Default 0.
_CTAIL = os.environ.get("T64_COMPILE_TAIL", "0")
assert _CTAIL in ("0", "1"), _CTAIL
COMPILE_TAIL = _CTAIL == "1"
_tail_compiled = None


def _tail_region(change, gain, shared, adapter, z16, x, keep):
    if gain != 1.0:
        change = change * gain
    if shared is not None:
        change = change + shared(z16)
    if adapter is not None:
        change = change + adapter(z16).float()
    return x + (change * keep).to(x.dtype).reshape_as(x)


def tail_region(change, gain, shared, adapter, z16, x, keep):
    global _tail_compiled
    if _tail_compiled is None:
        _tail_compiled = torch.compile(_tail_region, dynamic=False)
    return _tail_compiled(change, gain, shared, adapter, z16, x, keep)


# T64_COMPILE_VISIT=1 (tensor64-trainspeed 12-24; needs T64_ROUTE_ALL and T64_COMPILE_ROUTE): the visit's head, from
# the attention norm through attention (and the letter-4 re-read), the residual add and the route block, runs as one
# compiled region. The residual stream then has a single consumer per region, so its forward adds and the backward
# gradient fan-in adds (49 + 19 fp32 [micro, 512, 512] adds per micro pass, 35 ms per update on the 3070,
# GRADADD-20261224.md) fold into neighbouring fused kernels. Same math as the separate regions; close (fusion order).
# Default 0.
_CVISIT = os.environ.get("T64_COMPILE_VISIT", "0")
assert _CVISIT in ("0", "1"), _CVISIT
COMPILE_VISIT = _CVISIT == "1"
_visit_compiled = None


def _visit_region(attention, router, wide, x, geometry, gqa, attention_gain, reread_gain, ffn_gain, offset, bf=True):
    """norm_in + attention [+ add_norm + re-read] + residual add + _route_region, as R1.forward's eager code."""
    h = _norm_bf(x, attention_gain) if bf else _norm(x, attention_gain)
    read, kv = attention._eager(h, geometry, None, gqa, None, rotate)
    if reread_gain is not None:
        x2 = x + read
        h = _norm(x2, reread_gain)
        read, _ = attention._eager(h.to(torch.bfloat16) if bf else h, geometry, kv, gqa, None, rotate)
        y = x2 + read
    else:
        y = x + read
    pre = x.flatten(0, 1) if PREGATE else None
    z16, expert, mix, u1, u2 = _route_region(router, wide, y.flatten(0, 1), pre, ffn_gain, attention_gain, offset, bf)
    return y, z16, expert, mix, u1, u2


def visit_region(attention, router, wide, x, geometry, gqa, attention_gain, reread_gain, ffn_gain, offset):
    global _visit_compiled
    if _visit_compiled is None:
        _visit_compiled = torch.compile(_visit_region, dynamic=False)
    return _visit_compiled(attention, router, wide, x, geometry, gqa, attention_gain, reread_gain, ffn_gain, offset,
                           _bf_ok(x))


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
            nn.Sequential(linear(64), linear(WIDTH, 64, std=.001)) for _ in range(0 if P1 else PASSES - 1)
        ])
        self.shared = SwiGLU(SHARED_FFN) if SHARED_FFN else None


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.ffn = SwiGLU(1152)


def causal_projection(x, taps, history):
    result = x * taps[0].to(x.dtype)
    for lag, live in enumerate(history, 1):
        shifted = F.pad(x, (0, 0, lag, 0))[:, :x.size(1)]
        result = result + (shifted * live) * taps[lag].to(x.dtype)
    return result


class ScaledAttention(Attention):
    def __init__(self, *, canon, reuse_value):
        super().__init__(kv_heads=2)
        if canon:
            self.canon = nn.ParameterList()
            for projection in (self.q, self.k, self.v):
                taps = torch.zeros(3, projection.out_features)
                taps[0].fill_(1)
                self.canon.append(nn.Parameter(taps))
        if reuse_value:
            self.value_gain = nn.Parameter(torch.zeros(2))

    def split_kv_groups(self):
        """Split each group of four queries into two independent pairs at the same initial K/V."""
        for i, layer in enumerate((self.k, self.v), start=1):
            w = layer.weight.detach().unflatten(0, (2, HEAD))
            layer.weight = nn.Parameter(w.repeat_interleave(2, dim=0).flatten(0, 1))
            layer.out_features = 4 * HEAD
            taps = self.canon[i].detach().unflatten(1, (2, HEAD))
            self.canon[i] = nn.Parameter(taps.repeat_interleave(2, dim=1).flatten(1))
        if hasattr(self, "value_gain"):
            self.value_gain = nn.Parameter(self.value_gain.detach().repeat_interleave(2))

    def split_head_gates(self):
        """Give every output channel its own sigmoid, initialized at its head's gate."""
        self.gate_weight = nn.Parameter(self.gate_weight.detach().repeat_interleave(HEAD, dim=0))
        self.gate_bias = nn.Parameter(self.gate_bias.detach().repeat_interleave(HEAD))

    def forward(self, z, geometry, history, first_value, lexical=None):
        mask, cos, sin = geometry
        projections = (self.q(z), self.k(z), self.v(z))
        if hasattr(self, "canon"):
            projections = tuple(causal_projection(x, taps, history) for x, taps in zip(projections, self.canon))
        q, k, v = (x.unflatten(-1, (-1, HEAD)).transpose(1, 2) for x in projections)
        q = rotate(self._qk_norm(q, self.q_norm), cos, sin)
        k = rotate(self._qk_norm(k, self.k_norm), cos, sin)
        if first_value is not None:
            v = v + first_value * self.value_gain.to(v.dtype)[None, :, None, None]
        if lexical is not None:
            # Reuse the single block-2 lookup, after its causal filter and before its early gate.
            gate = F.linear(z, self.lexical_gate[None]).sigmoid()
            extra = gate * F.linear(lexical, self.lexical_value)
            v = v + extra.unflatten(-1, (2, HEAD)).transpose(1, 2).to(v.dtype)
        return self._attend(q, k, v, z, mask, True), v


def depth_scale(x):
    # RMSNorm has no learned gain here, so apply its scalar after projection.
    return (x.square().mean(-1) + 1e-5).rsqrt()


def depth_bank(completed, queries):
    """Project the completed groups once for all sublayers in this group."""
    values = torch.stack(completed, dim=-2)
    with torch.autocast(values.device.type, enabled=False):
        logits = F.linear(values, torch.stack(queries)) * depth_scale(values).unsqueeze(-1)
    return values, logits.unbind(-1), queries


def depth_mix(bank, partial, slot):
    """Block Attention Residuals (arXiv:2603.15031), independently at each token."""
    values, logits, queries = bank
    with torch.autocast(partial.device.type, enabled=False):
        active = (partial @ queries[slot]) * depth_scale(partial)
        weights = torch.cat((logits[slot], active.unsqueeze(-1)), dim=-1).softmax(-1)
        history = (weights[..., None, :-1] @ values).squeeze(-2)
        return history + weights[..., -1:] * partial


class ScaledDense(nn.Module):
    def __init__(self, hidden, *, canon=False, reuse_value=False, routed=False):
        super().__init__()
        self.attention = ScaledAttention(canon=canon, reuse_value=reuse_value)
        self.attention.add_gate()
        self.ffn = ScaledMoE() if routed else SwiGLU(hidden)


class ScaledMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = SwiGLU(1024)
        self.router = linear(EXPERTS)
        self.gate = nn.Parameter(torch.empty(EXPERTS, EXPERT_HIDDEN, WIDTH))
        self.up = nn.Parameter(torch.empty_like(self.gate))
        self.down = nn.Parameter(torch.empty(EXPERTS, WIDTH, EXPERT_HIDDEN))
        nn.init.normal_(self.gate, std=.02)
        nn.init.normal_(self.up, std=.02)
        nn.init.normal_(self.down, std=.02 / math.sqrt(39))

    def forward(self, x, live, offset):
        flat = x.flatten(0, 1)
        routed = flat.index_select(0, live)
        with torch.autocast(device_type=x.device.type, enabled=False):
            score = F.linear(routed.float(), self.router.weight.float()).sigmoid()
            experts = (score.detach() + offset).topk(TOPK, dim=-1).indices
            mix = score.gather(1, experts)
            mix = mix / mix.sum(1, keepdim=True).clamp_min(1e-9)
        if routed.is_cuda and torch.is_autocast_enabled("cuda") and live.numel():
            from .tiled import tiled_experts
            change, counts = tiled_experts(routed, routed, None, experts, self.gate, self.up, self.down, mix, TILE)
        else:
            inputs = routed.repeat_interleave(TOPK, dim=0)
            routes = experts.flatten()
            values = reference_experts(inputs, inputs, routes, self.gate, self.up, self.down)
            change = (values.view(-1, TOPK, WIDTH) * mix[..., None]).sum(1)
            counts = torch.bincount(routes, minlength=EXPERTS)
        return self.shared(x).flatten(0, 1).index_add(0, live, change).view_as(x), counts


def packed_segments(segment):
    """Return live token indexes and FLA offsets, resetting across rows and padding."""
    live = segment.ge(0)
    starts = live & F.pad(segment[:, 1:].ne(segment[:, :-1]), (1, 0), value=True)
    indexes = live.flatten().nonzero().flatten()
    offsets = torch.arange(indexes.numel(), device=segment.device, dtype=torch.long)
    return indexes, F.pad(offsets[starts.flatten()[indexes]], (0, 1), value=indexes.numel())


class DeltaDense(nn.Module):
    def __init__(self, layer_idx, hidden=1152, *, ffn=None):
        super().__init__()
        try:
            from fla.layers.gdn2 import GatedDeltaNet2
        except ImportError as exc:
            raise RuntimeError("Delta blocks require Flash Linear Attention with fla.layers.gdn2") from exc
        self.mixer = GatedDeltaNet2(
            hidden_size=WIDTH, head_dim=HEAD, num_heads=WIDTH // HEAD,
            expand_v=1.0, mode="chunk", conv_size=4, layer_idx=layer_idx,
        )
        self.ffn = SwiGLU(hidden) if ffn is None else ffn

    def read(self, z, indexes, offsets):
        flat = z.flatten(0, 1)
        if not indexes.numel():  # all padding; Lightning already skips unsupervised chunks
            return torch.zeros_like(z)
        read, _, _ = self.mixer(flat[indexes][None], cu_seqlens=offsets, use_cache=False)
        return torch.zeros_like(flat).index_copy(0, indexes, read[0].to(flat.dtype)).view_as(z)


class R1(nn.Module):
    def __init__(self, refinement=128, *, gqa=False, grouped=False, qat=None, backend="torch"):
        super().__init__()
        self.gqa, self.grouped, self.qat = gqa, grouped, qat
        if backend not in ("torch", "ada", "ada-tiled") or (backend != "torch" and not grouped):
            raise ValueError("Ada training requires a grouped R1 and a supported backend")
        self.backend = backend
        if backend != "torch" and not PRODUCTION_MOE:
            raise ValueError("Ada kernels are specialized for 29 x 512 top-2 experts; use backend torch")
        if VOCAB == 2048:
            self.embedding = nn.Embedding(2048, WIDTH)
            nn.init.normal_(self.embedding.weight, std=.02)
        else:
            # The two fresh arms must draw the same body regardless of table size.
            generator = torch.Generator().manual_seed(torch.initial_seed() ^ VOCAB)
            weight = torch.empty(((VOCAB + 63) // 64 * 64, WIDTH)).normal_(std=.02, generator=generator)
            weight[0].zero_()
            self.embedding = nn.Embedding.from_pretrained(weight, freeze=False, padding_idx=0)
        if DENSE_ARCH:
            self._init_dense()
            return
        self.dense = nn.ModuleList([Dense() for _ in range(3)])
        self.core = nn.ModuleList([Core() for _ in range(SITES if P1 else 5)])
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
        if not P1:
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
            self.pkm = PKM(WIDTH, gated=P1)
            if P1:
                self.pkm.deep = PKM(WIDTH, owns_values=False, gated=True)
        if ATTN_GATE:  # last and on a forked RNG: every other weight and the RNG state stay as without the gate
            with torch.random.fork_rng(devices=[]):
                for block in (*self.dense, *self.core):
                    block.attention.add_gate()
        if M1:
            self.m1_pass_embed = nn.Parameter(torch.zeros(PASSES, WIDTH))
            self.m1_state_mix = nn.Parameter(torch.ones(SITES))
            self.m1_anchor_mix = nn.Parameter(torch.zeros(SITES))
            self.m1_update_gain = nn.Parameter(torch.zeros(SITES - 5, WIDTH))

    def _init_dense(self):
        lexical = (64, 15, 14) if SCALED_GQA else (32, 15, 14) if DENSE_ARCH == "s2" else (32, 16, 15)
        if COMPACT_KLM:
            lexical = (32, 15, 14)
        if (self.backend != "torch" or self.qat is not None or M1 or P1 or HOLD or KEEP or HIST
                or RF.DS or RF.PKM or RF.ENGRAM_HOST or RF.ENGRAM_SITE2
                or (RF.ENGRAM_WIDTH, RF.ENGRAM_O3_BITS, RF.ENGRAM_O4_BITS) != lexical
                or RF.PASS_EMBED or RF.PASS_BIAS or not QK_NORM or not ATTN_GATE or ATTN_GATE_START != "fresh"):
            raise ValueError("Dense architecture requires its native lexical shape, QK norm and fresh head gates")
        self.engram = Engram()
        if SCALED_GQA:
            # Draw the same stem, first middle and exit weights for all three arms.
            blocks = [ScaledDense(1664, canon=True, reuse_value=i > 0) for i in range(24)]
            if S1_REFINEMENT == "s6-deep32":
                # Keep the same 24 attention initializations and corresponding
                # SwiGLU channels. Reinvest the remaining budget in eight blocks.
                hidden = 1152
                for block in blocks:
                    for layer in (block.ffn.gate, block.ffn.up):
                        layer.weight = nn.Parameter(layer.weight.detach()[:hidden].clone())
                        layer.out_features = hidden
                    down = block.ffn.down
                    down.weight = nn.Parameter(down.weight.detach()[:, :hidden].contiguous())
                    down.in_features = hidden
                blocks.extend(ScaledDense(hidden, canon=True, reuse_value=True) for _ in range(8))
            # Match all S5 random draws before changing the selected attention parameters.
            if S1_REFINEMENT == "s5-kv4":
                for block in blocks:
                    block.attention.split_kv_groups()
            elif S1_REFINEMENT == "s5-channel":
                for block in blocks:
                    block.attention.split_head_gates()
            elif S1_REFINEMENT == "s5-gdn2":
                # Replace the last local read in each group. Keep all initialized
                # S5 feed-forwards, the first-value source and every global read.
                for site in range(2, 24, 4):
                    blocks[site] = DeltaDense(site, ffn=blocks[site].ffn)
            if DENSE_ARCH == "s4":
                blocks[20:20] = [ScaledDense(1664, canon=True, reuse_value=True) for _ in range(16)]
            self.dense = nn.ModuleList(blocks)
            if DENSE_ARCH in ("s3", "s4"):
                # Two individual vectors use the existing undecayed AdamW group.
                self.pass_vectors = nn.ParameterList(nn.Parameter(torch.zeros(WIDTH)) for _ in range(2))
            # Only S3 reuses the middle. Never register a module twice in the checkpoint.
            self.block_order = (*range(20), *range(4, 24)) if DENSE_ARCH == "s3" else tuple(range(len(blocks)))
            visits = len(self.block_order)
            if S1_REFINEMENT == "lexical-v13":
                self.dense[12].attention.lexical_value = nn.Parameter(torch.zeros(2 * HEAD, WIDTH))
                self.dense[12].attention.lexical_gate = nn.Parameter(torch.zeros(WIDTH))
            elif S1_REFINEMENT == "block-attnres":
                # No choice before attention 1. The last query mixes the inputs to the head.
                self.depth_queries = nn.ParameterList(nn.Parameter(torch.zeros(WIDTH)) for _ in range(2 * visits))
        elif DENSE_ARCH == "s2":
            if (EXPERTS, EXPERT_HIDDEN, TOPK, EXPERT_FORM) != (8, 384, 2, "std") or TILE <= 1:
                raise ValueError("S2 requires tiled, fully private 8 × 384 experts with top 2")
            visits = 20
            self.dense = nn.ModuleList(DeltaDense(site, 1792) if site % 5 == 2
                                       else ScaledDense(1792, routed=site % 5 >= 3)
                                       for site in range(visits))
        elif DENSE_ARCH == "h1":
            self.dense = nn.ModuleList(
                Dense() if (site + 1) % 4 == 0 else DeltaDense(site) for site in range(12)
            )
            visits = 12
        else:
            self.dense = nn.ModuleList(Dense() for _ in range(6))
            self.k1_pass_embed = nn.Parameter(torch.zeros(3, WIDTH))
            self.k1_pass_gate = nn.Parameter(torch.zeros(3, WIDTH))
            visits = 14
        for block in self.dense:
            if isinstance(block, Dense):
                block.attention.add_gate()
        self.attention_gain = nn.Parameter(torch.ones(visits, WIDTH))
        self.ffn_gain = nn.Parameter(torch.ones(visits, WIDTH))
        self.final_gain = nn.Parameter(torch.ones(WIDTH))
        # Shared update protocol: there are no routed sites or checkpointed offsets.
        if DENSE_ARCH == "s2":
            self.register_buffer("route_ema", torch.full((8, EXPERTS), 1 / EXPERTS))
            self.register_buffer("route_offset", torch.zeros_like(self.route_ema))
        else:
            self.register_buffer("route_ema", torch.empty(0, 0), persistent=False)

    def _forward_scaled(self, ids, segment, pos):
        histories_for = flex_histories if FLEX_ATTN and segment.is_cuda else histories
        local, global_ = histories_for(segment, pos, 96), histories_for(segment, pos)
        history = ()
        if SCALED_GQA:
            history = tuple(((pos >= lag) & (segment >= 0) &
                             (segment == F.pad(segment, (lag, 0), value=-1)[:, :ids.size(1)]))[..., None]
                            for lag in (1, 2))
        if not SCALED_GQA or S1_REFINEMENT == "s5-gdn2":
            indexes, offsets = packed_segments(segment)
        period = 4 if SCALED_GQA else 5
        loads = []
        x = self.embedding(ids)
        first_value = None
        lexical = None
        use_depth = S1_REFINEMENT == "block-attnres"
        if use_depth:
            completed = []
            queries = tuple(self.depth_queries)
        order = self.block_order if SCALED_GQA else range(len(self.dense))
        for site, index in enumerate(order):
            block = self.dense[index]
            if DENSE_ARCH in ("s3", "s4") and site in (4, 20):
                x = x + self.pass_vectors[(site - 4) // 16]
            # Norms, attention windows and fresh Q/K/V history belong to the visit.
            # At a boundary, attention uses the last slot of the outgoing group.
            source = depth_mix(bank, x, 2 * (site % 4) - 1) if use_depth and site else x
            z = norm_in(source, self.attention_gain[site])
            if isinstance(block, DeltaDense):
                read = block.read(z, indexes, offsets).float()
            else:
                geometry = global_ if site % period == period - 1 else local
                read, value = block.attention(z, geometry, history, first_value, lexical if site == 12 else None)
                if SCALED_GQA and site == 0:
                    first_value = value
            if use_depth:
                if site % 4 == 0:
                    # The first source is the embedding. Thereafter add one completed group.
                    completed.append(x)
                    bank = depth_bank(completed, queries[2 * site:2 * site + 8])
                    x = read.float()
                else:
                    x = x + read
                h = norm_in(depth_mix(bank, x, 2 * (site % 4)), self.ffn_gain[site])
            else:
                x, h = add_norm(x, read, self.ffn_gain[site])
            if isinstance(block.ffn, ScaledMoE):
                ff, counts = block.ffn(h, indexes, self.route_offset[len(loads)])
                loads.append(counts)
            else:
                ff = block.ffn(h)
            x = x + ff
            if site == 1:
                x = self.engram(x, ids, pos)
                if S1_REFINEMENT == "lexical-v13":
                    x, lexical = x
        if use_depth:
            x = depth_mix(bank, x, -1)
        logits = F.linear(norm(x, self.final_gain), self.embedding.weight).float()
        if VOCAB != 2048:
            # Exclude PAD, KLM's BOS, and alignment rows before CE, ARC or sampling.
            # A finite floor keeps masked targets finite in the per-position CE.
            floor = torch.finfo(logits.dtype).min
            logits[..., :2 if VOCAB == 4100 else 1] = floor
            logits[..., VOCAB:] = floor
        return logits, torch.stack(loads) if loads else self.route_ema.to(dtype=torch.int64)

    def _forward_dense(self, ids, segment, pos):
        if SCALED_GQA or DENSE_ARCH == "s2":
            return self._forward_scaled(ids, segment, pos)
        geometry = (flex_histories(segment, pos) if FLEX_ATTN and segment.is_cuda
                    else histories(segment, pos))
        x = self.engram(self.embedding(ids), ids, pos)
        if DENSE_ARCH == "h1":
            indexes, offsets = packed_segments(segment)
            for site, block in enumerate(self.dense):
                if isinstance(block, DeltaDense):
                    read = block.read(norm_in(x, self.attention_gain[site]), indexes, offsets)
                    x, h = add_norm(x, read.float(), self.ffn_gain[site])
                    x = x + block.ffn(h)
                else:
                    x = self.dense_visit(x, block, site, geometry)
        else:
            x = self.dense_visit(x, self.dense[0], 0, geometry)
            for visit in range(3):
                base = x
                x = x + self.k1_pass_embed[visit]
                for index in range(4):
                    x = self.dense_visit(x, self.dense[index + 1], 1 + visit * 4 + index, geometry)
                # Bounded residual gain, initialized at one to preserve the pass at init.
                x = base + 2 * self.k1_pass_gate[visit].sigmoid() * (x - base)
            x = self.dense_visit(x, self.dense[-1], 13, geometry)
        logits = F.linear(norm(x, self.final_gain), self.embedding.weight).float()
        return logits, self.route_ema.to(dtype=torch.int64)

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
        if DENSE_ARCH:
            if self.qat is not None:
                raise ValueError("H1/K1 require native unquantized execution")
            return self._forward_dense(ids, segment, pos)
        if FLEX_ATTN and segment.is_cuda and HIST is None and not (self.backend != "torch" and FUSED_ATTN):
            geometry = flex_histories(segment, pos)
        else:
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
        route_all = ROUTE_ALL and not fast and not HOLD and not RF.PKM
        if route_all:
            keep = (segment >= 0).flatten()
            dead = (~keep).nonzero().flatten()
            keep = keep.to(torch.float32)[:, None]
        use_all = all_live or route_all
        tail = (COMPILE_TAIL and route_all and self.qat is None and (segment.is_cuda or _ROUTE_ANY_DEVICE))
        plain_route = (COMPILE_ROUTE and self.qat is None and not HOLD and not KEEP and not RF.PASS_EMBED
                       and not ROUTER_IN16 and not ROUTER_QBITS and not RF.PASS_BIAS and RF.ROUTER_TEMP == 1.0
                       and self.route_log is None and (segment.is_cuda or _ROUTE_ANY_DEVICE))
        visit_fused = COMPILE_VISIT and plain_route and route_all and not (self.gqa and len(geometry) == 4)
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
        if M1:
            anchor = x
        loads = [None] * SITES
        held = {}
        pass_logits = []
        assert not (HOLD and fast), "T64_HOLD needs the grouped/reference path"
        assert not (HIST is not None and fast), "T64_HIST needs the torch backend"
        assert not (KEEP and (HOLD or fast)), "T64_KEEP excludes HOLD and the fast path"
        assert not (RF.DS > 0 and HOLD), "T64_DS excludes HOLD"
        assert 0 <= KEEP < TOPK, KEEP
        for _outer in range(1 if P1 else 5 if HOLD else PASSES):
            for _inner in range(SITES if P1 else PASSES if HOLD else 5):
                visit, letter = (_inner, _outer) if HOLD else (_outer, _inner)
                core = self.core[letter]
                site = 5 * visit + letter
                reread = not P1 and letter == 4
                if P1 and site == P1_READ_SITES[0]:
                    x = self.pkm(x, live)
                if P1 and site == P1_READ_SITES[1]:
                    x = self.pkm.deep(x, live, values=self.pkm.values)
                if RF.ENGRAM_SITE2 and visit == 1 and letter == 0:  # before the second pass
                    x = self.second_read(x, far, qat)
                asks = RF.PKM and visit == 1 and letter == 0  # learned lookup: the query is the state after pass 1
                if asks:
                    asked = x
                    if not RF.PKM_LATE:
                        x = self.pkm(x, live)
                if M1:
                    if letter == 0:
                        x = x + self.m1_pass_embed[visit]
                    x = self.m1_state_mix[site] * x + self.m1_anchor_mix[site] * anchor
                layer_in = x
                geometry = site_geometry[site] if site_geometry is not None else geometry
                if visit_fused:
                    x, z16, expert, mix, u1, u2 = visit_region(
                        core.attention, core.router, self.wide, x, geometry, self.gqa, self.attention_gain[site + 2],
                        self.reread_gain[visit] if reread else None, self.ffn_gain[site + 2],
                        self.route_offset[site])
                    routed = True
                else:
                    read, kv = core.attention(norm_in(x, self.attention_gain[site + 2]), geometry,
                                              gqa=self.gqa, qat=qat, rotation=rotation)
                    if reread:
                        x, h = add_norm(x, read, self.reread_gain[visit])
                        read, _ = core.attention(h, geometry,
                                                 kv=kv, gqa=self.gqa, qat=qat, rotation=rotation)
                    x = x + read
                    tokens = x.flatten(0, 1)
                    routed = plain_route and not fast
                    if routed:
                        pre = layer_in.flatten(0, 1) if PREGATE else None
                        if not use_all:
                            tokens = tokens[live]
                            pre = pre[live] if pre is not None else None
                        z16, expert, mix, u1, u2 = route_region(core.router, self.wide, tokens, pre,
                                                                self.ffn_gain[site + 2], self.attention_gain[site + 2],
                                                                self.route_offset[site], use_all)
                    else:
                        z, z16 = norm_dual(tokens if use_all else tokens[live], self.ffn_gain[site + 2])
                if not routed:
                    if RF.PASS_EMBED:
                        pe = self.pass_embed[visit]
                        z = z + pe
                        z16 = z16 + pe.to(z16.dtype)
                    zr = z
                    if PREGATE:
                        pre = layer_in.flatten(0, 1)
                        zr = norm(pre if use_all else pre[live], self.attention_gain[site + 2])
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
                    if MOE_GAIN != 1.0 and not tail:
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
                    if MOE_GAIN != 1.0 and not tail:
                        change = change * MOE_GAIN
                    counts = (routes[:, None] == torch.arange(EXPERTS, device=x.device)).sum(0)
                if tail:  # route_all, so never the fast path
                    x = tail_region(change, MOE_GAIN, core.shared, core.adapters[visit - 1] if visit else None, z16, x, keep)
                else:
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
                    elif route_all:
                        x = x + (change * keep).to(x.dtype).reshape_as(x)
                    else:
                        x = x.flatten(0, 1).index_add(0, live, change.to(x.dtype)).reshape_as(x)
                if M1 and visit:
                    # Center at the native block output so zero gain logits preserve N1 exactly.
                    x = x + (0.1 * self.m1_update_gain[site - 5].tanh()) * (x - layer_in)
                if route_all and dead.numel():
                    counts = counts - torch.bincount(expert[dead].flatten(), minlength=EXPERTS).to(counts.dtype)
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
        if DENSE_ARCH and DENSE_ARCH != "s2":
            return
        if HOLD:  # statistics come from each layer's first visit only (sites 0..4)
            ema, off, ld = self.route_ema[:5], self.route_offset[:5], loads[:5]
            ema.lerp_(ld / ld.sum(-1, keepdim=True).clamp_min(1), .1)
            off.add_((1 / EXPERTS - ema).sign(), alpha=.001)
            off.sub_(off.mean(-1, keepdim=True)).clamp_(-RF.ROUTE_CLAMP, RF.ROUTE_CLAMP)
            return
        self.route_ema.lerp_(loads / loads.sum(-1, keepdim=True).clamp_min(1), .1)
        self.route_offset.add_((1 / EXPERTS - self.route_ema).sign(), alpha=.001)
        self.route_offset.sub_(self.route_offset.mean(-1, keepdim=True)).clamp_(-RF.ROUTE_CLAMP, RF.ROUTE_CLAMP)
