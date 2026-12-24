"""Opt-in R1 quantization-aware training with a straight-through derivative.

Fake W4 uses the actual half-split Q/K row order before 8-by-64 scale reduction.
FP32 operands are quantized to the exported grids. GEMM/SDPA use the trainer's
selected backend, so Q6 group flooring, expf and value-coefficient rounding are
evaluated separately with the fixed decoder. Never label a fake pass as deployed.
"""
import os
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


class _CastThrough(torch.autograd.Function):
    # Forward a low-precision value; return the adjoint in the source dtype
    # (same as autocast's cast backward followed by the identity STE).
    @staticmethod
    def forward(ctx, source, value):
        ctx.dtype = source.dtype
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.dtype), None


def _ste_cast(source, value):
    return _CastThrough.apply(source, value.detach())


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


def _grid_math(x, factor_init, steps, explicit):
    t = _tiles(x)
    scale = _scales(t)
    max_scale = scale.amax((-2, -1), keepdim=True)
    if explicit:
        factor = torch.full_like(max_scale, factor_init)
    else:
        factor = torch.full_like(max_scale, 32768.)
        for _ in range(steps):
            factor = torch.where((max_scale * factor).round() > 32767, factor * .5, factor)
    ok = ((max_scale * factor).round() <= 32767).all()
    q15 = (scale * factor).round().clamp_min(1.)
    eff = (q15 / factor).unsqueeze(-2).unsqueeze(-1)
    values = (t / eff).round().clamp(W4_MIN, W4_MAX)
    result = (values + 0.) * eff
    return result.reshape(*x.shape[:-1], -1)[..., :x.shape[-1]], factor, ok


torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
torch._dynamo.config.accumulated_recompile_limit = max(torch._dynamo.config.accumulated_recompile_limit, 512)
_grid_jit = torch.compile(_grid_math, dynamic=False, fullgraph=True)


def _grid_compiled(*args):
    global _grid_compiled
    try:
        return _grid_jit(*args)
    except Exception:  # toolchain issue: fall back to the identical eager math
        _grid_compiled = _grid_math
        return _grid_math(*args)


def _matrix_grid(weight, exponent, allowed):
    # One exponent PER matrix, even for a stack. No .item() or per-expert host loop.
    x = weight.detach().float()
    if exponent is not None:
        if not (0 <= exponent <= 30) or (allowed is not None and exponent not in allowed):
            raise ValueError("unsupported explicit exponent")
        result, factor, ok = (_grid_compiled if x.is_cuda else _grid_math)(x, 32768.0 / (1 << exponent), 0, True)
    else:
        choices = tuple(range(31)) if allowed is None else tuple(allowed)
        if not choices or min(choices) < 0 or max(choices) > 30:
            raise ValueError("invalid exponent set")
        result, factor, ok = (_grid_compiled if x.is_cuda else _grid_math)(x, 0.0, max(choices), False)
        if set(choices) != set(range(max(choices)+1)):
            legal = torch.zeros_like(factor, dtype=torch.bool)
            for val in choices:
                legal |= factor == 32768.0 / (1 << val)
            _require(legal.all(), "masked exponent")
    _require(ok, "unsupported matrix exponent")
    return result


def fake_w4(weight, exponent=None, allowed=(0, 1)):
    if weight.ndim != 2:
        raise ValueError("matrix required")
    return _ste(weight, _matrix_grid(weight, exponent, allowed))


def fake_w4_stack(weight, allowed=(0, 1)):
    if weight.ndim != 3:
        raise ValueError("expert stack required")
    return _ste(weight, _matrix_grid(weight, None, allowed))


_GENERATION = [0]


def _bump_generation(*_args, **_kwargs):
    _GENERATION[0] += 1


# Any optimizer step may change weights in place (fused kernels do not bump
# tensor versions), so cached quantized values are valid for one step only.
from torch.optim.optimizer import register_optimizer_step_post_hook as _reg_post
_reg_post(_bump_generation)


def _plain_values(weight, allowed):
    if weight.ndim != 2:
        raise ValueError("matrix required")
    return _matrix_grid(weight, None, allowed)


def _stack_values(weight, allowed):
    return _matrix_grid(weight, None, allowed)


def _rotary_values(weight, allowed):
    rows, cols = weight.shape
    x = weight.detach().reshape(-1, 32, 2, cols).transpose(1, 2).reshape(rows, cols)
    y = _matrix_grid(x, None, allowed)
    return y.reshape(-1, 2, 32, cols).transpose(1, 2).reshape(rows, cols)


def fake_rotary_w4(weight, allowed=(0, 1)):
    # Trainer uses interleaved rotation. Export forms Q15 tiles after row permutation.
    rows, cols = weight.shape
    x = weight.detach().reshape(-1, 32, 2, cols).transpose(1, 2).reshape(rows, cols)
    y = _matrix_grid(x, None, allowed)
    y = y.reshape(-1, 2, 32, cols).transpose(1, 2).reshape(rows, cols)
    return _ste(weight, y)


def _fake_math(x, limit: float, head: bool, half: bool, floor_scale: bool):
    y = x.float()
    amax = y.abs().amax(dim=-1, keepdim=True)
    ok = torch.ones((), dtype=torch.bool, device=y.device)
    if half:
        scale = _f16(amax / limit)
        if floor_scale:
            scale = scale.clamp_min(F16_MIN_NORMAL)
        else:
            scale = torch.where(scale == 0, torch.full_like(scale, F16_MIN_NORMAL), scale)
        scale = torch.where(amax == 0, torch.ones_like(scale), scale)
        ok = torch.isfinite(scale).all()
    else:
        scale = amax.clamp_min(1e-8) / limit
    scaled = y / scale if head else y * scale.reciprocal()
    codes = torch.round(scaled).clamp(-limit, limit) + 0.
    return codes * scale, ok




# --- fused row fake-quant (Triton, bit-exact with _fake_math) ---------------
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _ld

    _FQ_ROWS = max(1, int(os.environ.get("T64_FQ_ROWS", "8")))

    @triton.jit
    def _fq_kernel(x_ptr, o_ptr, bad_ptr, cols, nrows, limit, F16MIN,
                   HEAD: tl.constexpr, HALF: tl.constexpr, FLOOR: tl.constexpr, BLOCK: tl.constexpr,
                   ROWS: tl.constexpr = 8, OUT_BF16: tl.constexpr = False):
        # v25: ROWS rows per program. Per-row math unchanged (bit-exact vs the
        # one-row version; verified in tools/dw_sweep.py fq section).
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        offs = tl.arange(0, BLOCK)
        m = (rows[:, None] < nrows) & (offs[None, :] < cols)
        ptr = rows[:, None].to(tl.int64) * cols + offs[None, :]
        y = tl.load(x_ptr + ptr, mask=m, other=0.).to(tl.float32)
        amax = tl.max(tl.abs(y), axis=1)
        if HALF:
            scale = _ld.div_rn(amax, limit).to(tl.float16).to(tl.float32)
            if FLOOR:
                scale = tl.maximum(scale, F16MIN)
            else:
                scale = tl.where(scale == 0, F16MIN, scale)
            scale = tl.where(amax == 0, 1.0, scale)
            fin = (scale == scale) & (scale != float("inf"))
            tl.store(bad_ptr + rows, (~fin).to(tl.int8), mask=rows < nrows)
        else:
            scale = _ld.div_rn(tl.maximum(amax, 1e-8), limit)
        sc = scale[:, None]
        if HEAD:
            s = _ld.div_rn(y, sc)
        else:
            s = y * _ld.div_rn(1.0, sc)
        codes = tl.minimum(tl.maximum(_ld.rint(s), -limit), limit) + 0.
        if OUT_BF16:
            tl.store(o_ptr + ptr, (codes * sc).to(tl.bfloat16), mask=m)
        else:
            tl.store(o_ptr + ptr, codes * sc, mask=m)

    def _fake_fused(x, limit, head, half, floor_scale, bf16=False):
        src = x.detach().contiguous()
        cols = src.shape[-1]
        rows = src.numel() // cols
        out = torch.empty(src.shape, device=src.device, dtype=torch.bfloat16 if bf16 else torch.float32)
        # v17: the finite-scale flag exists only for HALF; activations skip its fill/eq/all kernels.
        bad = torch.zeros(rows, device=src.device, dtype=torch.int8) if half else out
        if rows:
            _fq_kernel[((rows + _FQ_ROWS - 1) // _FQ_ROWS,)](src, out, bad, cols, rows, float(limit), F16_MIN_NORMAL,
                                HEAD=head, HALF=half, FLOOR=floor_scale, OUT_BF16=bf16,
                                BLOCK=triton.next_power_of_2(cols), ROWS=_FQ_ROWS,
                                num_warps=4 if cols >= 512 else 2)
        return out, ((bad == 0).all() if half else None)
except Exception:  # pragma: no cover
    _fake_fused = None


def _fake(x, limit, *, head=False, half=False, floor_scale=False):
    fn = _fake_fused if (x.is_cuda and _fake_fused is not None and x.shape[-1] <= 8192) else _fake_math
    out, ok = fn(x.detach(), float(limit), head, half, floor_scale)
    if half:
        _require(ok, "nonfinite scale")
    return _ste(x, out)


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
    _values: dict = field(default_factory=dict, init=False, repr=False, compare=False)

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
        # Fresh autograd per forward. Quantized values are reused only while the
        # parameter is unmodified (same storage version), i.e. across microbatches.
        scope = replace(self)
        scope._cache = {}
        scope._values = self._values
        return scope

    def weight(self, weight, rotary=False):
        if not self.weights:
            return weight
        if not isinstance(weight, torch.nn.Parameter):
            return fake_w4(weight, allowed=self.allowed_exponents)
        key = id(weight), rotary
        if key not in self._cache:
            self._cache[key] = _ste(weight, self._hit(weight, rotary)[2].clone())
        return self._cache[key]

    def _hit(self, weight, rotary):
        key = id(weight), rotary
        hit = self._values.get(key)
        if hit is None or hit[0] != (_GENERATION[0], weight._version) or hit[1] is not weight or hit[2] is None:
            fn = _stack_values if weight.ndim == 3 else _rotary_values if rotary else _plain_values
            hit = ((_GENERATION[0], weight._version), weight, fn(weight, self.allowed_exponents))
            self._values[key] = hit
        return hit

    def weight_bf16(self, weight, rotary=False):
        # bf16 view of the per-step quantized value; None when not applicable.
        if not self.weights or not isinstance(weight, torch.nn.Parameter) or not weight.is_cuda:
            return None
        key = id(weight), rotary, "bf16"
        if key not in self._cache:
            hit = self._hit(weight, rotary)  # v17: no unused FP32 clone/STE node per forward
            if len(hit) < 4:
                hit = hit[:3] + (hit[2].to(torch.bfloat16),)
                self._values[(id(weight), rotary)] = hit
            self._cache[key] = _ste_cast(weight, hit[3])
        return self._cache[key]

    def expert_view(self, weight):
        # T64_QAT_TILE: detached W4 values of an expert stack for kernels that write the master .grad themselves (ragged.py).
        # Their weight gradient is taken at the W4 values and lands on the fp32 master unchanged: the straight-through estimator.
        # Same per-step cache as weight()/weight_bf16(); bf16 on CUDA (what the kernel reads), fp32 elsewhere.
        if not self.weights:
            return weight.detach()
        if not weight.is_cuda:
            return self._hit(weight, False)[2]
        # CUDA: keep only the bf16 copy (the fp32 one would hold ~0.5 GB for the five N1 expert layers); _hit() recomputes if asked.
        key = id(weight), False
        hit = self._values.get(key)
        if hit is None or hit[0] != (_GENERATION[0], weight._version) or hit[1] is not weight or len(hit) < 4:
            hit = ((_GENERATION[0], weight._version), weight, None, _stack_values(weight, self.allowed_exponents).to(torch.bfloat16))
            self._values[key] = hit
        return hit[3]

    def activate_bf16(self, x):
        if not self.act:
            return x.to(torch.bfloat16)
        if not (x.is_cuda and _fake_fused is not None and x.shape[-1] <= 8192):
            return fake_act(x).to(torch.bfloat16)
        out, _ = _fake_fused(x, ACT_MAX, False, False, False, bf16=True)
        return _ste_cast(x, out)

    def activate(self, x):
        return fake_act(x) if self.act else x

    def linear(self, module, x, rotary=False):
        if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16:
            w = self.weight_bf16(module.weight, rotary)
            if w is not None:
                return F.linear(self.activate_bf16(x), w)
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
