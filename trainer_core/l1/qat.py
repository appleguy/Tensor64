"""Opt-in R1 quantization-aware training with a straight-through derivative.

Fake W4 uses the actual half-split Q/K row order before 8-by-64 scale reduction.
FP32 operands are quantized to the exported grids. GEMM/SDPA use the trainer's
selected backend, so Q6 group flooring, expf and value-coefficient rounding are
evaluated separately with the fixed decoder. Never label a fake pass as deployed.
"""
from dataclasses import dataclass, field, replace
import torch
from torch.nn import functional as F

W4_MAX, W4_MIN = 7, -8
ACT_MAX = 8191
W8_MAX = KV_MAX = 127
F16_MIN_NORMAL = 2.0 ** -14
TILE_ROWS, TILE_COLS = 8, 64


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, quantized):
        return quantized

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _ste(source, quantized):
    # Avoid quantized - source cancellation in half-way and signed-zero cases.
    return _StraightThrough.apply(source, quantized.detach())


def _f16(value):
    return value.to(torch.float16).float()


def _require(condition, message):
    if condition.is_cuda:
        torch._assert_async(condition, message)
    elif not bool(condition):
        raise ValueError(message)


def _tiles(x):
    rows, cols = x.shape[-2:]
    if rows % TILE_ROWS:
        raise ValueError("W4 rows must be a multiple of 8")
    groups = (cols + TILE_COLS - 1) // TILE_COLS
    if cols != groups * TILE_COLS:
        x = F.pad(x, (0, groups * TILE_COLS - cols))
    return x.reshape(*x.shape[:-2], rows // TILE_ROWS, TILE_ROWS, groups, TILE_COLS)


def _scales(t):
    # Preserve division, including asymmetry close to binary32 ties.
    return torch.maximum(t.amax((-3, -1)) / 7., -t.amin((-3, -1)) / 8.).clamp_min(1e-8)


def tile_scales(weight):
    return _scales(_tiles(weight.detach().float()))


def choose_exponent(scales, allowed=(0, 1)):
    limit = float(scales.detach().amax())
    for exponent in range(31):
        if round(limit * (32768.0 / (1 << exponent))) <= 32767:
            if allowed is not None and exponent not in allowed:
                raise ValueError(f"unsupported exponent {exponent}")
            return exponent
    raise ValueError("no supported exponent fits")


def _matrix_grid(weight, exponent, allowed):
    # One exponent PER matrix, even for a stack. No .item() or per-expert host loop.
    x = weight.detach().float()
    t = _tiles(x)
    scale = _scales(t)
    max_scale = scale.amax((-2, -1), keepdim=True)
    if exponent is not None:
        if not (0 <= exponent <= 30) or (allowed is not None and exponent not in allowed):
            raise ValueError("unsupported explicit exponent")
        factor = torch.full_like(max_scale, 32768.0 / (1 << exponent))
    else:
        choices = tuple(range(31)) if allowed is None else tuple(allowed)
        if not choices or min(choices) < 0 or max(choices) > 30:
            raise ValueError("invalid exponent set")
        factor = torch.full_like(max_scale, 32768.)
        for _ in range(max(choices)):
            factor = torch.where((max_scale * factor).round() > 32767, factor * .5, factor)
        if set(choices) != set(range(max(choices)+1)):
            legal = torch.zeros_like(max_scale, dtype=torch.bool)
            for val in choices:
                legal |= factor == 32768.0 / (1 << val)
            _require(legal.all(), "masked exponent")
    _require(((max_scale * factor).round() <= 32767).all(), "unsupported matrix exponent")
    q15 = (scale * factor).round().clamp_min(1.)
    eff = (q15 / factor).unsqueeze(-2).unsqueeze(-1)
    values = (t / eff).round().clamp(W4_MIN, W4_MAX)
    # Canonicalize negative zero as the integer pack does.
    result = (values + 0.) * eff
    return result.reshape(*x.shape[:-1], -1)[..., :x.shape[-1]]


def fake_w4(weight, exponent=None, allowed=(0, 1)):
    if weight.ndim != 2:
        raise ValueError("matrix required")
    return _ste(weight, _matrix_grid(weight, exponent, allowed))


def fake_w4_stack(weight, allowed=(0, 1)):
    if weight.ndim != 3:
        raise ValueError("expert stack required")
    return _ste(weight, _matrix_grid(weight, None, allowed))


def fake_rotary_w4(weight, allowed=(0, 1)):
    # Trainer uses interleaved rotation. Export forms Q15 tiles after row permutation.
    rows, cols = weight.shape
    x = weight.detach().reshape(-1, 32, 2, cols).transpose(1, 2).reshape(rows, cols)
    y = _matrix_grid(x, None, allowed)
    y = y.reshape(-1, 2, 32, cols).transpose(1, 2).reshape(rows, cols)
    return _ste(weight, y)


def _fake(x, limit, *, head=False, half=False, floor_scale=False):
    y = x.detach().float()
    amax = y.abs().amax(dim=-1, keepdim=True)
    if half:
        scale = _f16(amax / limit)
        if floor_scale:
            scale = scale.clamp_min(F16_MIN_NORMAL)
        else:
            scale = torch.where(scale == 0, torch.full_like(scale, F16_MIN_NORMAL), scale)
        scale = torch.where(amax == 0, torch.ones_like(scale), scale)
        _require(torch.isfinite(scale).all(), "nonfinite scale")
    else:
        scale = amax.clamp_min(1e-8) / limit
    scaled = y / scale if head else y * scale.reciprocal()
    codes = torch.round(scaled).clamp(-limit, limit) + 0.
    return _ste(x, codes * scale)


def fake_act(x):
    return _fake(x, ACT_MAX)


def fake_q(x):
    return _fake(x, ACT_MAX, head=True)


def fake_kv(x):
    return _fake(x, KV_MAX, half=True, floor_scale=True)


def fake_f16_rows(table):
    return _ste(table, _f16(table.detach()))


def fake_w8(weight):
    return _fake(weight, W8_MAX, half=True)


@dataclass
class QAT:
    weights: bool = True
    act: bool = True
    router: bool = True
    kv: bool = True
    engram: bool = True
    head: bool = True
    adapter: bool = True
    allowed_exponents: tuple = (0, 1)
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def mode(cls, name):
        if name in ("none", "", None):
            return None
        if name == "w4":
            return cls(act=False, router=False, kv=False, engram=False)
        if name == "full":
            return cls()
        raise ValueError(f"unknown QAT mode {name!r}")

    def forward_scope(self):
        # Never retain autograd graphs, quantized buffers or stale shared weights across updates.
        return replace(self)

    def weight(self, weight, rotary=False):
        if not self.weights:
            return weight
        if not isinstance(weight, torch.nn.Parameter):
            return fake_w4(weight, allowed=self.allowed_exponents)
        key = id(weight), rotary
        if key not in self._cache:
            fn = fake_w4_stack if weight.ndim == 3 else fake_rotary_w4 if rotary else fake_w4
            self._cache[key] = fn(weight, allowed=self.allowed_exponents)
        return self._cache[key]

    def activate(self, x):
        return fake_act(x) if self.act else x

    def linear(self, module, x, rotary=False):
        return F.linear(self.activate(x), self.weight(module.weight, rotary))

    def expert(self, weight, x):
        return F.linear(self.activate(x), self.weight(weight))

    def project_adapter(self, first, second, x):
        return self.linear(second, self.linear(first, x)) if self.adapter else second(first(x))

    def route(self, module, z):
        weight = fake_w8(module.weight) if self.router else module.weight
        return F.linear(z.float(), weight)

    def embed(self, table, ids):
        return F.embedding(ids, self.weight(table) if self.head else table)

    def engram_rows(self, table, ids):
        # Gather first. The gradient of the entire 8M-row bank must stay sparse.
        active = F.embedding(ids, table, sparse=True)
        return fake_f16_rows(active) if self.engram else active

    def readout(self, table, z):
        return F.linear(self.activate(z), self.weight(table)) if self.head else F.linear(z, table)

    def encode_kv(self, x):
        return fake_kv(x) if self.kv else x

    def encode_q(self, x):
        return fake_q(x) if self.kv else x
