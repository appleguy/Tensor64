"""Experimental compile-friendly Q13/Q6 and int8 KV STE primitives.

Device-agnostic tensor operations; callers must supply finite float32 tensors,
rows divisible by 8, columns divisible by 4 and at most 4096 columns. The
FP64 GEMM computes integer dots exactly (bound 4096*8191*8 < 2**53). This is
not yet integrated into shared_c_qat or validated end-to-end on CUDA.
Invalid overflowing accumulators raise an asynchronous device assertion; on
CUDA this may invalidate the context, so enforce the guest range beforehand.
"""
import torch
import torch.nn.functional as F


def _div32(a, b):
    """Round a float32 division via float64 to avoid device reciprocal shortcuts.

    Only finite, nonzero-normal denominators in the QAT contract are supported;
    CUDA/compiled bit parity still requires physical validation.
    """
    return (a.to(torch.float64) / (b.to(torch.float64) if isinstance(b, torch.Tensor) else b)).to(torch.float32)


def _check_geometry(x, weight):
    # Static checks only; no device-to-host value reads under torch.compile.
    if x.dtype != torch.float32 or weight.dtype != torch.float32 or x.device != weight.device:
        raise ValueError('matching float32 tensors required')
    if x.ndim < 1 or weight.ndim != 2 or x.numel() == 0 or weight.numel() == 0:
        raise ValueError('nonempty vector and matrix required')
    rows, cols = weight.shape
    if rows % 8 or cols % 4 or cols > 4096 or x.shape[-1] != cols:
        raise ValueError('unsupported Q6 matrix geometry')


def _checked_q6(total):
    # The shared-C checked GEMV rejects accumulators outside signed int32.
    # Async assertion stays inside fullgraph instead of synchronizing the host.
    torch._assert_async(torch.all((total >= -2147483648) & (total <= 2147483647)),
                        'Q6 accumulator overflow')
    return total


def linear_fp64_ste(x, weight):
    _check_geometry(x, weight)
    rows, cols = weight.shape
    groups = (cols + 63) // 64
    tiles = F.pad(weight.detach(), (0, groups * 64 - cols)).reshape(rows // 8, 8, groups, 64).permute(0, 2, 1, 3)
    source = (_div32(tiles.abs().amax((-1, -2), keepdim=True), 7.0)).clamp_min(1e-8)
    codes = torch.round(_div32(tiles, source)).clamp(-8, 7).permute(0, 2, 1, 3).reshape(rows, groups * 64)[:, :cols]
    scales = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1, 32767).to(torch.int64)
    flat = x.detach().reshape(-1, cols)
    scale = _div32(flat.abs().amax(-1).clamp_min(1e-8), 8191.0)
    act = torch.round(flat * _div32(torch.ones_like(scale), scale)[:, None]).clamp(-8191, 8191)
    total = torch.zeros((flat.shape[0], rows), dtype=torch.int64, device=x.device)
    for g in range(groups):
        start, end = g * 64, min((g + 1) * 64, cols)
        dot = (act[:, start:end].to(torch.float64) @ codes[:, start:end].to(torch.float64).T).to(torch.int64)
        total = total + torch.div(dot * scales[:, g].repeat_interleave(8), 512, rounding_mode='floor')
    exact = _checked_q6(total).to(torch.float32) * (scale[:, None] / 64.0)
    exact = torch.where(exact == 0, torch.zeros_like(exact), exact).reshape(*x.shape[:-1], rows)
    surrogate = F.linear(x, weight)
    return exact + (surrogate - surrogate.detach())


def kv_ste(x):
    peak = x.detach().abs().amax(-1).clamp_min(1e-8)
    scale = _div32(peak, 127.0)
    code = torch.round(x.detach() * _div32(torch.ones_like(scale), scale)[..., None]).clamp(-127, 127)
    return code * scale[..., None] + (x - x.detach())


def linear_int8_ste(x, weight):
    """INT8 limb candidate; exact group integer dot, unvalidated on CUDA.

    M is padded to 16 and K to 64 for the int8 GEMM backend. Gradients use
    dense float linear STE; no data-dependent host checks or graph breaks.
    """
    _check_geometry(x, weight)
    rows, cols = weight.shape
    groups = (cols + 63) // 64
    tiles = F.pad(weight.detach(), (0, groups * 64 - cols)).reshape(rows // 8, 8, groups, 64).permute(0, 2, 1, 3)
    source = (_div32(tiles.abs().amax((-1, -2), keepdim=True), 7.0)).clamp_min(1e-8)
    codes = torch.round(_div32(tiles, source)).clamp(-8, 7).permute(0, 2, 1, 3).reshape(rows, groups * 64).to(torch.int8)
    scales = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1, 32767).to(torch.int64)
    flat = x.detach().reshape(-1, cols)
    scale = _div32(flat.abs().amax(-1).clamp_min(1e-8), 8191.0)
    act = torch.round(flat * _div32(torch.ones_like(scale), scale)[:, None]).clamp(-8191, 8191).to(torch.int32)
    hi = torch.div(act + 64, 128, rounding_mode='floor')
    lo = act - 128 * hi
    pad_m = (-flat.shape[0]) % 16
    hi = F.pad(hi.to(torch.int8), (0, groups * 64 - cols, 0, pad_m))
    lo = F.pad(lo.to(torch.int8), (0, groups * 64 - cols, 0, pad_m))
    total = torch.zeros((flat.shape[0] + pad_m, rows), dtype=torch.int64, device=x.device)
    for g in range(groups):
        start, end = g * 64, (g + 1) * 64
        wt = codes[:, start:end].T.contiguous()
        dot = torch._int_mm(lo[:, start:end].contiguous(), wt) + 128 * torch._int_mm(hi[:, start:end].contiguous(), wt)
        total = total + torch.div(dot.to(torch.int64) * scales[:, g].repeat_interleave(8), 512, rounding_mode='floor')
    exact = _checked_q6(total[:flat.shape[0]]).to(torch.float32) * (scale[:, None] / 64.0)
    exact = torch.where(exact == 0, torch.zeros_like(exact), exact).reshape(*x.shape[:-1], rows)
    surrogate = F.linear(x, weight)
    return exact + (surrogate - surrogate.detach())


def linear_batched_fp64_ste(x, weight):
    """Batched-group FP64 GEMM candidate, reducing GEMM launch count.

    Each group's integer dot remains separate until after its own Q15 scaling
    and floor. Valid input and numerical bounds match linear_fp64_ste.
    """
    _check_geometry(x, weight)
    rows, cols = weight.shape
    groups = (cols + 63) // 64
    tiles = F.pad(weight.detach(), (0, groups * 64 - cols)).reshape(rows // 8, 8, groups, 64).permute(0, 2, 1, 3)
    source = (_div32(tiles.abs().amax((-1, -2), keepdim=True), 7.0)).clamp_min(1e-8)
    codes = torch.round(_div32(tiles, source)).clamp(-8, 7).permute(1, 0, 2, 3).reshape(groups, rows, 64)
    scales = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1, 32767).to(torch.int64).T.repeat_interleave(8, dim=1)
    flat = x.detach().reshape(-1, cols)
    scale = _div32(flat.abs().amax(-1).clamp_min(1e-8), 8191.0)
    act = torch.round(flat * _div32(torch.ones_like(scale), scale)[:, None]).clamp(-8191, 8191)
    act = F.pad(act, (0, groups * 64 - cols)).reshape(-1, groups, 64).permute(1, 0, 2)
    dots = torch.bmm(act.to(torch.float64), codes.to(torch.float64).transpose(1, 2)).to(torch.int64)
    total = torch.div(dots * scales[:, None, :], 512, rounding_mode='floor').sum(0, dtype=torch.int64)
    exact = _checked_q6(total).to(torch.float32) * (scale[:, None] / 64.0)
    exact = torch.where(exact == 0, torch.zeros_like(exact), exact).reshape(*x.shape[:-1], rows)
    surrogate = F.linear(x, weight)
    return exact + (surrogate - surrogate.detach())


def linear_chunk_ste(x, weight):
    """Int32 8-column chunk candidate, with independent per-group floor."""
    _check_geometry(x, weight)
    rows, cols = weight.shape
    groups = (cols + 63) // 64
    tiles = F.pad(weight.detach(), (0, groups * 64 - cols)).reshape(rows // 8, 8, groups, 64).permute(0, 2, 1, 3)
    source = (_div32(tiles.abs().amax((-1, -2), keepdim=True), 7.0)).clamp_min(1e-8)
    codes = torch.round(_div32(tiles, source)).clamp(-8, 7).permute(0, 2, 1, 3).reshape(rows, groups * 64).to(torch.int32)
    scales = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1, 32767).to(torch.int64)
    flat = x.detach().reshape(-1, cols)
    scale = _div32(flat.abs().amax(-1).clamp_min(1e-8), 8191.0)
    act = torch.round(flat * _div32(torch.ones_like(scale), scale)[:, None]).clamp(-8191, 8191).to(torch.int32)
    act = F.pad(act, (0, groups * 64 - cols))
    total = torch.zeros((flat.shape[0], rows), dtype=torch.int64, device=x.device)
    for g in range(groups):
        dot = torch.zeros((flat.shape[0], rows), dtype=torch.int32, device=x.device)
        for start in range(g * 64, (g + 1) * 64, 8):
            dot = dot + (act[:, None, start:start + 8] * codes[None, :, start:start + 8]).sum(-1, dtype=torch.int32)
        total = total + torch.div(dot.to(torch.int64) * scales[:, g].repeat_interleave(8), 512, rounding_mode='floor')
    exact = _checked_q6(total).to(torch.float32) * (scale[:, None] / 64.0)
    exact = torch.where(exact == 0, torch.zeros_like(exact), exact).reshape(*x.shape[:-1], rows)
    surrogate = F.linear(x, weight)
    return exact + (surrogate - surrogate.detach())
