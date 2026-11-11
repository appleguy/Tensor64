"""Experimental compile-friendly Q13/Q6 and int8 KV STE primitives.

Device-agnostic tensor operations; callers must supply finite float32 tensors,
rows divisible by 8, columns divisible by 4 and at most 4096 columns. The
FP64 GEMM computes integer dots exactly (bound 4096*8191*8 < 2**53). This is
not yet integrated into shared_c_qat or validated on CUDA hardware.
"""
import torch
import torch.nn.functional as F


def linear_fp64_ste(x, weight):
    rows, cols = weight.shape
    groups = (cols + 63) // 64
    tiles = F.pad(weight.detach(), (0, groups * 64 - cols)).reshape(rows // 8, 8, groups, 64).permute(0, 2, 1, 3)
    source = (tiles.abs().amax((-1, -2), keepdim=True) / 7.0).clamp_min(1e-8)
    codes = torch.round(tiles / source).clamp(-8, 7).permute(0, 2, 1, 3).reshape(rows, groups * 64)[:, :cols]
    scales = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1, 32767).to(torch.int64)
    flat = x.detach().reshape(-1, cols)
    scale = flat.abs().amax(-1).clamp_min(1e-8) / 8191.0
    act = torch.round(flat * (1.0 / scale)[:, None]).clamp(-8191, 8191)
    total = torch.zeros((flat.shape[0], rows), dtype=torch.int64, device=x.device)
    for g in range(groups):
        start, end = g * 64, min((g + 1) * 64, cols)
        dot = (act[:, start:end].to(torch.float64) @ codes[:, start:end].to(torch.float64).T).to(torch.int64)
        total = total + torch.div(dot * scales[:, g].repeat_interleave(8), 512, rounding_mode='floor')
    exact = total.to(torch.float32) * (scale[:, None] / 64.0)
    exact = torch.where(exact == 0, torch.zeros_like(exact), exact).reshape(*x.shape[:-1], rows)
    surrogate = F.linear(x, weight)
    return exact + (surrogate - surrogate.detach())


def kv_ste(x):
    peak = x.detach().abs().amax(-1).clamp_min(1e-8)
    scale = peak / 127.0
    code = torch.round(x.detach() * (1.0 / scale)[..., None]).clamp(-127, 127)
    return code * scale[..., None] + (x - x.detach())
