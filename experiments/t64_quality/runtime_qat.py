"""Reference STE primitives for the G3 CPU/ROM numeric contract.

Not yet connected to the trainer: Q6 tile GEMVs and the attention path must
also be matched before enabling a runtime-matching training mode.
"""
import torch


def _symmetric_codes(x: torch.Tensor, maximum: int):
    if x.dtype != torch.float32 or x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError('expected nonempty float32 vectors')
    # C computes amax/maximum, then inverse and x*inverse, each in float32;
    # division x/scale directly can choose different codes near a half tie.
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / float(maximum)
    codes = torch.round(x * scale.reciprocal()).clamp(-maximum, maximum)
    return codes, scale


def act_q13(x: torch.Tensor):
    """t64_quantize_act: per-vector Q13 codes and FP32 scale."""
    torch._assert_async(torch.isfinite(x).all(), "nonfinite activation")
    return _symmetric_codes(x, 8191)


def kv_int8(x: torch.Tensor):
    """t64_kv_store_ctx: per-token, per-head int8 codes and FP32 scale."""
    return _symmetric_codes(x, 127)


def ste_dequant(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor):
    """Use dequantized forward values with identity gradient for x."""
    return (codes * scale).detach() + (x - x.detach())


def q6_gemv_codes(act_codes: torch.Tensor, weight_codes: torch.Tensor, scales_q15: torch.Tensor):
    """Reference Q6 integer dot: floor each 64-wide group's product before summing.

    Inputs: act [..., cols], weight [rows, cols], scales [rows//8, cols//64].
    Returns int64, so callers must enforce the C int32 output bound. This is a
    correctness reference, not a production GPU kernel.
    """
    if weight_codes.ndim != 2:
        raise ValueError('expected matrix')
    rows, cols = weight_codes.shape
    if rows % 8 or cols % 64 or act_codes.shape[-1] != cols or scales_q15.shape != (rows // 8, cols // 64):
        raise ValueError('invalid Q6 tile geometry')
    groups = cols // 64
    a = act_codes.to(torch.int64).reshape(*act_codes.shape[:-1], 1, groups, 64)
    w = weight_codes.to(torch.int64).reshape(rows, groups, 64)
    dots = (a * w).sum(dim=-1)
    scale = scales_q15.to(torch.int64).repeat_interleave(8, dim=0)
    return torch.div(dots * scale, 512, rounding_mode='floor').sum(dim=-1)
