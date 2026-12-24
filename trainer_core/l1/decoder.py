"""Fixed-point reference decoder for the L1 R1 export contract.

One segment (a causal run with ``pos`` starting at zero) is decoded with the
proposed arithmetic for a future N64 guest:

* every matrix is W4 with 8x64 Q15 tiles, one shared exponent and the checked
  Q6 GEMV from ``gemv_i4.c`` (activations quantized to +-8191);
* the router is W8 (signed +-127, stored binary16 row scale, FP32 accumulator);
* K/V are per-position, per-head INT8 with binary16 scales, Q is +-8191 and
  the softmax/coefficient path is ``e2e_core.c`` (division, ``t64_expf``);
* the Engram table is binary16 and its gate uses ``t64_expf``;
* the tied head is the W4 embedding matrix.

The class also runs the float, FP16, ideal-INT8-cache and component-isolation
variants used by the parity report.  A batched segment pass is exact for the
integer paths: every dot is accumulated in int64 (through float64, which is
exact for these magnitudes), with a separate scalar host oracle. This is not console evidence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import quant
from .export import check_tensors

from .architecture import (
    BANKS, CONTEXT, EXPERTS, HASH_SALTS, HEAD, KV_HEADS, LETTERS, ORDERS, Q_HEADS, R1Architecture,
    SITES as SITES, STEMS, VOCAB as VOCAB, WIDTH,
)

F32 = np.float32
U32 = 0xFFFFFFFF
SQRT_WIDTH = np.float32(np.sqrt(512.0))


@dataclass
class Variant:
    """A precision variant.  ``auto`` follows the weight mode."""

    name: str
    weights: str = "float"      # float | fp16 | w4
    act: str = "float"          # float | q6
    attn: str = "float"         # float | ideal | fixed
    router: str = "float"       # float | w8
    head: str = "auto"          # auto | float | w4 | packed
    adapter: str = "auto"       # auto | float | w4 | packed
    engram: str = "f32"         # f32 | f16
    gate: str = "auto"          # auto | float | guest
    fold16: bool = False         # Experimental LUV path, W4 inputs only

    @property
    def weight_only_w4(self) -> bool:
        return self.weights == "w4" and self.act == "float"

    @property
    def guest_nonlinear(self) -> bool:
        if self.gate == "guest":
            return True
        if self.gate == "float":
            return False
        return self.act == "q6"


BASE_VARIANTS = {
    "float": Variant("float"),
    "fp16": Variant("fp16", weights="fp16"),
    "ideal_kv": Variant("ideal_kv", attn="ideal"),
    "fp16_kv": Variant("fp16_kv", attn="fp16"),
    "w4": Variant("w4", weights="w4"),
    "w4_fp16_kv": Variant("w4_fp16_kv", weights="w4", attn="fp16"),
    "w4_ideal_kv": Variant("w4_ideal_kv", weights="w4", attn="ideal"),
    "fixed_kv": Variant("fixed_kv", attn="fixed"),
    "full-fold16": Variant("full-fold16", weights="w4", act="q6", attn="fixed", router="w8",
                           head="packed", adapter="packed", engram="f16", fold16=True),
    "full": Variant("full", weights="w4", act="q6", attn="fixed", router="w8",
                    head="packed", adapter="packed", engram="f16"),
}

ISOLATION_VARIANTS = {
    "float+head": Variant("float+head", head="packed"),
    "float+router": Variant("float+router", router="w8"),
    "float+adapter": Variant("float+adapter", adapter="packed"),
    "float+table": Variant("float+table", engram="f16"),
    "full-head": Variant("full-head", weights="w4", act="q6", attn="fixed",
                         router="w8", head="float", adapter="packed", engram="f16"),
    "full-router": Variant("full-router", weights="w4", act="q6", attn="fixed",
                           router="float", head="packed", adapter="packed", engram="f16"),
    "full-adapter": Variant("full-adapter", weights="w4", act="q6", attn="fixed",
                            router="w8", head="packed", adapter="float", engram="f16"),
    "full-table": Variant("full-table", weights="w4", act="q6", attn="fixed",
                          router="w8", head="packed", adapter="packed", engram="f32"),
    "float-full": Variant("float-full", weights="float", act="q6", attn="fixed",
                          router="w8", head="packed", adapter="packed", engram="f16"),
    "w4-ideal": Variant("w4-ideal", weights="w4", attn="ideal", router="w8"),
}


# ---------------------------------------------------------------------------
# numpy helpers
# ---------------------------------------------------------------------------


def rne(value: np.ndarray) -> np.ndarray:
    return quant.rne_f32_to_i32(value)


def sigmoid_float(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (F32(1.0) / (F32(1.0) + np.exp(-x))).astype(np.float32)


def sigmoid_guest(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (F32(1.0) / (F32(1.0) + quant.expf(-x))).astype(np.float32)


def silu(gate: np.ndarray, guest: bool) -> np.ndarray:
    gate = np.asarray(gate, dtype=np.float32)
    if guest:
        return ((gate / (F32(1.0) + quant.expf(-gate))) * F32(1.0)).astype(np.float32)
    return (gate * sigmoid_float(gate)).astype(np.float32)


def silu_product(gate: np.ndarray, up: np.ndarray, guest: bool) -> np.ndarray:
    gate = np.asarray(gate, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    if guest:
        return ((gate / (F32(1.0) + quant.expf(-gate))) * up).astype(np.float32)
    return ((gate * sigmoid_float(gate)) * up).astype(np.float32)


def floor_div_pow2(value: np.ndarray, shift: int) -> np.ndarray:
    divisor = np.int64(1) << np.int64(shift)
    quotient = value // divisor
    remainder = value % divisor
    return quotient - (remainder < 0).astype(np.int64)


def rope_apply(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Half-split rotation, x [T, heads, 64], cos/sin [T, 32]."""
    half = x.shape[-1] // 2
    a = x[..., :half].copy()
    b = x[..., half:].copy()
    c = np.asarray(cos, dtype=np.float32)[:, None, :]
    s = np.asarray(sin, dtype=np.float32)[:, None, :]
    out = np.empty_like(x)
    out[..., :half] = a * c - b * s
    out[..., half:] = b * c + a * s
    return out


def attention_float_batched(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal,
                            heads: int = Q_HEADS, *, prefix_exact=False) -> np.ndarray:
    """FP32 causal GQA attention, q [T,H,64], k/v [T,KV,64]."""
    length = q.shape[0]
    heads_per_kv = heads // k.shape[1]
    out = np.empty_like(q)
    assert causal.shape == (length, len(k))
    for head in range(heads):
        kv = head // heads_per_kv
        query = q[:, head, :].astype(np.float32)
        key = k[:, kv, :].astype(np.float32)
        value = v[:, kv, :].astype(np.float32)
        if prefix_exact:
            # Keep the channel reduction independent of the number of keys.
            scores = np.einsum("id,jd->ij", query, key, optimize=False)
        else:
            scores = np.matmul(query, key.T)
        scores = (scores * F32(0.125)).astype(np.float32)
        scores = np.where(causal, scores, F32(-np.inf))
        maximum = scores.max(axis=1, keepdims=True)
        # libm and SIMD expf can round the trailing elements differently.
        precision = np.float64 if prefix_exact else np.float32
        weights = np.exp(scores - maximum, dtype=precision).astype(np.float32)
        total = quant.seq_sum(weights, axis=1)[:, None]
        weights = (weights / total).astype(np.float32)
        if prefix_exact:
            # Increasing-key order. Masked future weights are exactly zero.
            out[:, head, :] = np.einsum("ij,jd->id", weights, value, optimize=False)
        else:
            out[:, head, :] = np.matmul(weights, value)
    return out


def _encode_head(x, ideal):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise quant.QuantError("non-finite KV")
    a = np.max(np.abs(x), axis=-1)
    scale = a / F32(127)
    if not ideal:
        scale = np.maximum(quant.f16_round(scale), quant.MIN_NORMAL_F16)
    scale = np.where(a == 0, F32(1), scale)
    if not np.isfinite(scale).all():
        raise quant.QuantError("non-finite stored KV scale")
    q = np.clip(np.rint(x * (F32(1) / scale)[..., None]), -127, 127).astype(np.int8)
    return q, scale if ideal else scale.astype(np.float16)


def quantize_kv_heads(k, v, ideal):
    return (*_encode_head(k, ideal), *_encode_head(v, ideal))


def quantize_q_heads(q):
    if not np.isfinite(q).all():
        raise quant.QuantError("non-finite query")
    scale = np.maximum(np.max(np.abs(q), axis=-1), F32(1e-8)) / F32(8191)
    return np.clip(np.rint(q / scale[..., None]), -8191, 8191).astype(np.int16), scale


@dataclass(frozen=True)
class History:
    data: tuple

    def __len__(self):
        return len(self.data[0])

    def append(self, other):
        return History(tuple(np.concatenate((x, y)) for x, y in zip(self.data, other.data, strict=True)))


# ---------------------------------------------------------------------------
# weight sources
# ---------------------------------------------------------------------------


class Weights:
    """Lazily materialize matrices from the FP32 checkpoint or the W4 pack."""

    def __init__(self, pack, state: dict, refinement: int):
        check_tensors(state)    # also refuses QK-norm, which this decoder does not apply
        self.pack = pack
        self.state = state
        self.refinement = refinement
        self._f32 = {}
        self._f16 = {}
        self._w4 = {}
        self._router = {}
        self._stack = {}
        self._dequant = {}
        self._rows_f16 = None

    # -- checkpoint matrices ------------------------------------------------
    def state_f32(self, name: str) -> np.ndarray:
        if name not in self._f32:
            if self.pack is not None and self.pack.has(name) and self.pack.tensors[name]["kind"] == "f32be":
                self._f32[name] = self.pack.f32(name)
                return self._f32[name]
            tensor = self.state[name]
            array = tensor.detach().cpu().float().numpy() if hasattr(tensor, "detach") \
                else np.asarray(tensor, dtype=np.float32)
            array = np.ascontiguousarray(array, dtype=np.float32)
            if ".attention.q." in name or ".attention.k." in name:
                array = quant.permute_interleaved_to_half_split(array, HEAD)
            self._f32[name] = array
        return self._f32[name]

    def state_f16(self, name: str) -> np.ndarray:
        if name not in self._f16:
            self._f16[name] = quant.f16_round(self.state_f32(name))
        return self._f16[name]

    # -- pack matrices ------------------------------------------------------
    def pack_w4(self, name: str) -> quant.W4:
        if name not in self._w4:
            self._w4[name] = self.pack.w4(name)
        return self._w4[name]

    def pack_stack(self, name: str) -> quant.W4Stack:
        if name not in self._stack:
            stack = self.pack.w4(name)
            if not isinstance(stack, quant.W4Stack):
                raise TypeError(f"{name} is not a W4 stack")
            self._stack[name] = stack
        return self._stack[name]

    def pack_router(self, name: str) -> quant.W8:
        if name not in self._router:
            self._router[name] = self.pack.w8(name)
        return self._router[name]

    def dequant(self, name: str) -> np.ndarray:
        if name not in self._dequant:
            self._dequant[name] = self.pack_w4(name).dequant()
        return self._dequant[name]

    def dequant_stack(self, name: str) -> np.ndarray:
        key = "dequant:" + name
        if key not in self._dequant:
            stack = self.pack_stack(name)
            self._dequant[key] = np.stack(
                [stack.plane(i).dequant() for i in range(stack.codes.shape[0])])
        return self._dequant[key]

    def state_stack(self, name: str, f16: bool = False) -> np.ndarray:
        key = ("state16:" if f16 else "state:") + name
        if key not in self._dequant:
            source = name if name in self.state else name + ".weight"
            array = self.state[source]
            array = array.detach().cpu().float().numpy() if hasattr(array, "detach") \
                else np.asarray(array, dtype=np.float32)
            array = np.ascontiguousarray(array, dtype=np.float32)
            if f16:
                array = quant.f16_round(array)
            self._dequant[key] = array
        return self._dequant[key]

    # -- Engram rows --------------------------------------------------------
    def engram_rows(self, keys: np.ndarray, f16: bool) -> np.ndarray:
        if f16:
            if self._rows_f16 is None:
                self._rows_f16 = self.pack.engram_rows()
            table = self._rows_f16
        else:
            table = self.state["engram.rows.weight"]
        if table.shape[0] != sum(BANKS):   # keys are hashed for these bank sizes: another table reads wrong rows
            raise ValueError(f"memory table has {table.shape[0]} rows; this decoder is built for {sum(BANKS)}")
        return np.asarray(table[keys], dtype=np.float32)



# ---------------------------------------------------------------------------
# attention caches
# ---------------------------------------------------------------------------


class BatchAttention:
    """The extra read uses its own last letter's K/V without a fresh write."""

    def __init__(self, decoder):
        self.d = decoder

    def read(self, prefix, x, gain_name, gain_index, pos, kv=None):
        q = self.d.project_q(prefix, x, gain_name, gain_index, pos)
        if kv is None:
            kv = self.d.encode_history(*self.d.project_kv(prefix, x, gain_name, gain_index, pos))
        return self.d.attend_out(prefix, q, kv, self.d._mask), kv


class StepAttention:
    """18 independent histories indexed by application, three extra reads with no append."""

    def __init__(self, decoder):
        self.d = decoder
        self.cache = {}
        self.segment = None
        self.index = 0

    def read(self, prefix, x, gain_name, gain_index, pos, kv=None):
        q = self.d.project_q(prefix, x, gain_name, gain_index, pos)
        if kv is None:
            assert gain_name == "attention_gain"
            key = (prefix, gain_index)
            item = self.d.encode_history(*self.d.project_kv(prefix, x, gain_name, gain_index, pos))
            kv = self.cache[key].append(item) if key in self.cache else item
            self.cache[key] = kv
        else:
            assert gain_name == "reread_gain"
            assert self.cache[(prefix, self.d.program.rereads[gain_index].history)] is kv
        assert len(kv) == self.index + 1
        visible = self.segment[:len(kv)] == self.segment[self.index]
        if self.segment[self.index] < 0:
            visible[:-1] = False
        return self.d.attend_out(prefix, q, kv, visible[None]), kv


# ---------------------------------------------------------------------------
# decoder
# ---------------------------------------------------------------------------


def _row(ids, pos, segment):
    """Use one reset rule for the attention mask, RoPE and causal Engram."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 1 or not 0 < len(ids) <= CONTEXT or np.any((ids < 0) | (ids >= VOCAB)):
        raise ValueError("expected one R1 row of in-vocabulary IDs")
    segment = np.zeros_like(ids) if segment is None else np.asarray(segment, dtype=np.int64)
    if segment.shape != ids.shape:
        raise ValueError("expected one segment per token")
    start = np.r_[True, segment[1:] != segment[:-1]]
    labels = segment[start & (segment >= 0)]
    if len(np.unique(labels)) != len(labels):
        raise ValueError("a segment cannot resume after a boundary")
    index = np.arange(len(ids))
    relative = np.where(segment < 0, -1, index - np.maximum.accumulate(np.where(start, index, 0)))
    if pos is not None and not np.array_equal(relative, pos):
        raise ValueError("positions must reset with segment boundaries")
    return ids, relative, segment


class Decoder:
    def __init__(self, weights: Weights, variant: Variant, *, down_patch=None):
        bound = getattr(weights.pack, "down_patch", None)
        if bound is not None:
            if down_patch is not None and down_patch.encode() != bound.encode():
                raise ValueError("different patch already bound to image")
            down_patch = bound
        if down_patch is not None and (variant.weights != "w4" or variant.act != "q6"):
            raise ValueError("down patch requires packed W4 and Q6")
        self.down_patch = down_patch
        self.w = weights
        self.variant = variant
        self.pack = weights.pack
        self.state = weights.state
        self.refinement = weights.refinement
        self.program = R1Architecture(self.refinement)
        if self.pack is not None:
            self.program.check_config(self.pack.config)
        self.rope_cos, self.rope_sin = quant.rope_tables(CONTEXT)
        self.guest = variant.guest_nonlinear
        self.proposed = {}

    # -- matrices -----------------------------------------------------------
    def _mode(self, component: str):
        if component == "auto":
            return self.variant.weights
        return component

    def matrix(self, name: str, component: str = "auto", f16: bool = False) -> np.ndarray:
        mode = self._mode(component)
        if mode == "float":
            return self.w.state_f16(name) if f16 else self.w.state_f32(name)
        if mode == "fp16":
            return self.w.state_f16(name)
        if mode == "w4":
            return quant.f16_round(self.w.dequant(name)) if f16 else self.w.dequant(name)
        raise ValueError(f"unknown weight mode {mode}")

    def matrix_stack(self, name: str, component: str = "auto") -> np.ndarray:
        mode = self._mode(component)
        if mode == "float":
            return self.w.state_stack(name)
        if mode == "fp16":
            return self.w.state_stack(name, f16=True)
        if mode == "w4":
            return self.w.dequant_stack(name)
        raise ValueError(f"unknown weight mode {mode}")

    def _project(self, x, weight):
        """Match incremental GEMV in the weight-only W4 diagnostic.

        GEMM can change reduction order with the number of tokens or selected
        expert rows. The fixed-point decoder and fast FP baselines have their
        own numerical contracts.
        """
        x = np.asarray(x, dtype=np.float32)
        if self.variant.weight_only_w4:
            return np.matmul(x[:, None, :], weight.T)[:, 0, :]
        return np.matmul(x, weight.T).astype(np.float32)

    def linear(self, name: str, x: np.ndarray, component: str = "auto") -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if component == "packed":
            return self.gemv_q6(self.w.pack_w4(name), x)
        mode = self._mode(component)
        if mode in ("float", "fp16"):
            return self._project(x, self.matrix(name, component))
        if mode == "w4":
            if self.variant.act == "q6" and component == "auto":
                return self.gemv_q6(self.w.pack_w4(name), x)
            return self._project(x, self.w.dequant(name))
        raise ValueError(f"unknown weight mode {mode}")

    def gemv_q6(self, matrix: quant.W4, x: np.ndarray, *, patch=None) -> np.ndarray:
        codes = matrix.codes
        scales = matrix.scales
        rows, cols = codes.shape
        length = x.shape[0]
        if not np.isfinite(x).all():
            raise quant.QuantError("non-finite activation")
        act_scale = np.maximum(np.abs(x).max(axis=-1), F32(1e-8)) / F32(8191)
        act = np.clip(np.rint(x * (F32(1) / act_scale)[:, None]), -8191, 8191).astype(np.int16)
        if self.variant.fold16:
            act = quant.round_fold16(act)
        if matrix.exponent < 0 or matrix.exponent > quant.MAX_EXPONENT:
            raise quant.UnsupportedExponent(matrix.exponent)
        assert scales.shape == ((cols + 63)//64, rows//8)
        acc = np.zeros((length, rows), dtype=np.int64)
        for group in range(scales.shape[0]):
            start = group * 64
            stop = min(cols, start + 64)
            dot = np.matmul(codes[:, start:stop].astype(np.float64),
                            act[:, start:stop].astype(np.float64).T)
            if np.any(np.abs(dot) > quant.INT32_MAX):
                raise quant.Q6Overflow("group dot exceeds int32")
            product = dot.astype(np.int64) * np.repeat(scales[group].astype(np.int64), 8)[:, None]
            if matrix.exponent <= 9:
                scaled = floor_div_pow2(product, 9 - matrix.exponent)
            else:
                factor = np.int64(1) << np.int64(matrix.exponent - 9)
                if np.any(product > quant.INT64_MAX // factor) or \
                        np.any(product < quant.INT64_MIN // factor):
                    raise quant.Q6Overflow("scale product overflows int64")
                scaled = product * factor
            acc += scaled.T
            if np.any(acc < quant.INT32_MIN) or np.any(acc > quant.INT32_MAX):
                raise quant.Q6Overflow("intermediate overflow")
        if patch is not None:
            acc += patch.delta_q6(act)
        if np.any(acc < quant.INT32_MIN) or np.any(acc > quant.INT32_MAX):
            raise quant.Q6Overflow("Q6 score exceeds checked int32")
        factor = (act_scale / F32(64.0)).astype(np.float32)[:, None]
        out = acc.astype(np.float32) * factor
        out[out == 0.0] = 0.0
        return out

    def gemv_q6_stack(self, name: str, plane: int, x: np.ndarray) -> np.ndarray:
        matrix = self.w.pack_stack(name).plane(plane)
        patch = self.down_patch
        if patch is not None and patch.name == name and patch.expert == plane:
            return self.gemv_q6(matrix, x, patch=patch)
        return self.gemv_q6(matrix, x)

    def expert_linear(self, name: str, plane: int, x: np.ndarray) -> np.ndarray:
        if self.variant.weights == "w4" and self.variant.act == "q6":
            return self.gemv_q6_stack(name, plane, x)
        weight = self.matrix_stack(name)[plane]
        return self._project(x, weight)

    def router_scores(self, name: str, z: np.ndarray) -> np.ndarray:
        if self.variant.router == "float":
            weight = self.w.state_f32(name)
            return self._project(z, weight)
        return quant.w8_scores(self.w.pack_router(name), z)

    def gain(self, name: str, index=None):
        value = self.w.state_f32(name)
        return value[index] if index is not None else value

    def norm_gain(self, x, name, index=None):
        gain = self.gain(name, index)
        return self.norm_unit(x) * gain

    def norm_unit(self, x):
        variance = quant.seq_sum(x * x) / F32(x.shape[-1])
        inv = F32(1) / np.sqrt(variance + F32(1e-5))
        return x * inv[..., None]

    # -- attention ----------------------------------------------------------
    def project_q(self, prefix, x, gain_name, gain_index, pos):
        z = self.norm_gain(x, gain_name, gain_index)
        q = self.linear(f"{prefix}.q.weight", z)
        return rope_apply(q.reshape(len(x), Q_HEADS, HEAD), self.rope_cos[pos],
                          self.rope_sin[pos])

    def project_kv(self, prefix, x, gain_name, gain_index, pos):
        z = self.norm_gain(x, gain_name, gain_index)
        k = self.linear(f"{prefix}.k.weight", z)
        v = self.linear(f"{prefix}.v.weight", z)
        k = rope_apply(k.reshape(len(x), KV_HEADS, HEAD), self.rope_cos[pos],
                       self.rope_sin[pos])
        return k, v.reshape(len(x), KV_HEADS, HEAD)

    def encode_history(self, k, v):
        mode = self.variant.attn
        if mode == "float":
            return History((k, v))
        if mode == "fp16":
            return History((k.astype(np.float16), v.astype(np.float16)))
        if mode in ("ideal", "fixed"):
            return History(quantize_kv_heads(k, v, ideal=mode == "ideal"))
        raise ValueError(mode)

    def attend_out(self, prefix, q, history, causal):
        exact = self.variant.weight_only_w4
        if self.variant.attn in ("float", "fp16"):
            out = attention_float_batched(q, *history.data, causal, prefix_exact=exact)
        elif self.variant.attn == "ideal":
            kc, ks, vc, vs = history.data
            out = attention_float_batched(q, kc * ks[..., None], vc * vs[..., None], causal,
                                          prefix_exact=exact)
        else:
            qc, qs = quantize_q_heads(q)
            out = quant.attention_fixed(qc, qs, *history.data, causal)
        return self.linear(f"{prefix}.o.weight", out.reshape(len(q), -1))

    # -- engram -------------------------------------------------------------
    def engram_keys(self, ids, pos):
        ids = np.asarray(ids, dtype=np.int64)
        length = len(ids)
        previous = []
        for step in (1, 2, 3):
            shifted = np.zeros(length, dtype=np.int64)
            if length > step:
                shifted[step:] = ids[:length - step]
            previous.append(shifted)
        keys = [previous[0] * VOCAB + ids]
        offset = BANKS[0]
        for index, (salt, size) in enumerate(zip(HASH_SALTS, BANKS[1:])):
            order = ORDERS[index + 1]
            h = np.full(length, salt, dtype=np.uint64)
            terms = list(reversed(previous[:order - 1])) + [ids]
            for term in terms:
                h = ((h ^ term.astype(np.uint64)) * np.uint64(16777619)) & np.uint64(U32)
            keys.append((h & np.uint64(size - 1)).astype(np.int64) + offset)
            offset += size
        order = np.asarray(ORDERS, dtype=np.int64)
        present = pos[:, None] >= (order[None, :] - 1)
        return np.stack(keys, axis=1), present

    def engram_features(self, ids, pos):
        keys, present = self.engram_keys(ids, pos)
        length = len(ids)
        f16 = self.variant.engram == "f16"
        rows = self.w.engram_rows(keys.reshape(-1), f16).reshape(length, 8, 32)
        mask = np.repeat(present, 32, axis=1).astype(np.float32)
        raw = rows.reshape(length, 256) * mask
        taps = self.w.state_f32("engram.filter")
        features = raw.copy()
        for delay in range(4):
            if length <= delay:
                continue
            shifted = raw[:length - delay] if delay else raw
            valid = (pos[delay:] >= delay)[:, None].astype(np.float32)
            features[delay:] = (features[delay:] +
                                shifted * taps[delay][None, :] * valid).astype(np.float32)
        return (features * mask).astype(np.float32)

    def engram_apply(self, x, features):
        key = self.linear("engram.key.weight", features)
        value = self.linear("engram.value.weight", features)
        h = self.norm_unit(x)
        k = self.norm_unit(key)
        dot = quant.seq_sum(h * k)
        if self.guest:
            gate = sigmoid_guest((dot / SQRT_WIDTH).astype(np.float32))
        else:
            gate = sigmoid_float((dot / SQRT_WIDTH).astype(np.float32))
        return (gate[:, None] * value).astype(np.float32)

    def engram(self, x, ids, pos):
        return self.engram_apply(x, self.engram_features(ids, pos))

    def engram_last(self, x, ids, pos):
        features = self.engram_features(ids, pos)[-1:]
        return self.engram_apply(x, features)

    # -- feed-forward -------------------------------------------------------
    def swiglu(self, x, prefix):
        z = x
        g = self.linear(f"{prefix}.gate.weight", z)
        u = self.linear(f"{prefix}.up.weight", z)
        ff = silu_product(g, u, self.guest)
        return self.linear(f"{prefix}.down.weight", ff)

    def expert(self, prefix, plane, u1, u2):
        g = self.expert_linear(f"{prefix}.gate", plane, u1)
        u = self.expert_linear(f"{prefix}.up", plane, u2)
        ff = silu_product(g, u, self.guest)
        return self.expert_linear(f"{prefix}.down", plane, ff)

    def adapter(self, z, letter, index):
        a = f"core.{letter}.adapters.{index}.0.weight"
        b = f"core.{letter}.adapters.{index}.1.weight"
        mode = self.variant.adapter
        if mode == "packed":
            return self.gemv_q6(self.w.pack_w4(b),
                                self.gemv_q6(self.w.pack_w4(a), z))
        if mode == "float":
            return self._project(self._project(z, self.w.state_f32(a)), self.w.state_f32(b))
        if mode == "w4":
            da = self.w.dequant(a)
            db = self.w.dequant(b)
            return self._project(self._project(z, da), db)
        # auto
        return self.linear(b, self.linear(a, z))

    # -- blocks -------------------------------------------------------------
    def dense_visit(self, x, prefix, index, pos, attn):
        read, _ = attn.read(f"{prefix}.attention", x, "attention_gain", index, pos)
        x = (x + read).astype(np.float32)
        z = self.norm_gain(x, "ffn_gain", index)
        return (x + self.swiglu(z, f"{prefix}.ffn")).astype(np.float32)

    def head(self, x, component):
        z = self.norm_gain(x, "final_gain")
        return self.linear("embedding.weight", z, component)

    # -- public -------------------------------------------------------------
    def run(self, ids, forced=None, pos=None, segment=None):
        ids, pos, segment = _row(ids, pos, segment)
        length = len(ids)
        causal = np.tril(np.ones((length, length), dtype=bool))
        self._mask = ((segment[:, None] == segment[None, :]) & causal & (segment[:, None] >= 0)) | \
            ((segment[:, None] < 0) & np.eye(length, dtype=bool))
        x = self.embed(ids)
        attn = BatchAttention(self)
        return self._run_with(x, ids, pos, attn, forced)

    def run_incremental(self, ids, forced=None, pos=None, segment=None):
        ids, pos, segment = _row(ids, pos, segment)
        attn = StepAttention(self)
        logits, routes = [], []
        for t in range(len(ids)):
            x = self.embed(ids[t:t + 1])
            step_pos = pos[t:t + 1]
            attn.segment = segment
            attn.pos_prefix = pos[:t + 1]
            attn.index = t
            out, selected = self._step(x, ids[:t + 1], step_pos, attn, forced, t)
            logits.append(out)
            routes.append(selected)
        assert len(attn.cache) == len(self.program.visits) and all(len(h) == len(ids) for h in attn.cache.values())
        self.last_cache_bytes = sum(v.nbytes for h in attn.cache.values() for v in h.data)
        return np.concatenate(logits, axis=0), np.concatenate(routes, axis=1)

    def embed(self, ids):
        mode = self.variant.weights
        if self.variant.head != "auto":
            mode = "w4" if self.variant.head == "packed" else self.variant.head
        if mode == "w4":
            table = self.w.dequant("embedding.weight")
        elif mode == "fp16":
            table = self.w.state_f16("embedding.weight")
        else:
            table = self.w.state_f32("embedding.weight")
        return np.ascontiguousarray(table[ids], dtype=np.float32)

    def _run_with(self, x, ids, pos, attn, forced, t=None):
        for op in self.program.visits[:STEMS]:
            x = self.dense_visit(x, op.weight, op.history, pos, attn)
            if op.inject_engram:
                memory = self.engram(x, ids, pos) if t is None else self.engram_last(x, ids, attn.pos_prefix)
                x = (x + memory).astype(np.float32)
        routes = []
        for op in self.program.core:
            force = None if forced is None else forced[op.route_site]
            if force is not None and t is not None:
                force = force[t:t + 1]
            x, selected = self.core_visit_routes(x, op.letter, op.pass_index, pos, attn, force, None)
            routes.append(selected)
        coda = self.program.visits[-1]
        x = self.dense_visit(x, coda.weight, coda.history, pos, attn)
        return self.head(x, self.variant.head), np.stack(routes)

    def core_visit_routes(self, x, letter, visit, pos, attn, forced, _):
        op = self.program.core[len(LETTERS) * visit + letter]
        site, prefix = op.route_site, op.weight
        read, kv = attn.read(f"{prefix}.attention", x, "attention_gain", op.history, pos)
        x = (x + read).astype(np.float32)
        if op.reads == 2:
            read, _ = attn.read(f"{prefix}.attention", x, "reread_gain", visit, pos,
                                kv=kv)
            x = (x + read).astype(np.float32)
        z = self.norm_gain(x, "ffn_gain", op.history)
        logits = self.router_scores(f"{prefix}.router.weight", z)
        score = sigmoid_guest(logits) if self.guest else sigmoid_float(logits)
        offset = self.w.state_f32("route_offset")[site]
        ranked = (score + offset).astype(np.float32)
        self.proposed[site] = np.argsort(-ranked, axis=1, kind="stable")[:, :2]
        if forced is None:
            selected = self.proposed[site]
        else:
            selected = np.asarray(forced, dtype=np.int64)
        mix = np.take_along_axis(score, selected, axis=1)
        mix = (mix / np.maximum(quant.seq_sum(mix, axis=1)[:, None],
                                F32(1e-9))).astype(np.float32)
        u1 = self.norm_unit((z + self.swiglu(z, "wide")).astype(np.float32))
        u2 = self.norm_unit((u1 + self.swiglu(u1, "wide")).astype(np.float32))
        outputs = np.zeros((len(x), 2, WIDTH), dtype=np.float32)
        for expert in range(EXPERTS):
            rows0 = np.nonzero(selected[:, 0] == expert)[0]
            rows1 = np.nonzero(selected[:, 1] == expert)[0]
            if not len(rows0) and not len(rows1):
                continue
            rows = np.union1d(rows0, rows1)
            out = self.expert(prefix, expert, u1[rows], u2[rows])
            if len(rows0):
                outputs[rows0, 0] = out[np.searchsorted(rows, rows0)]
            if len(rows1):
                outputs[rows1, 1] = out[np.searchsorted(rows, rows1)]
        change = (outputs[:, 0] * mix[:, 0, None] +
                  outputs[:, 1] * mix[:, 1, None]).astype(np.float32)
        if op.adapter is not None:
            change = (change + self.adapter(z, letter, op.adapter)).astype(np.float32)
        return (x + change).astype(np.float32), selected

    def _step(self, x, ids, pos, attn, forced, t):
        return self._run_with(x, ids, pos, attn, forced, t=t)
