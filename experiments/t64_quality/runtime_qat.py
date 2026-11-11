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


def runtime_linear_reference(x: torch.Tensor, weight: torch.Tensor):
    """CPU-oriented reference for Q13/i4-Q15/Q6 linear, with linear STE.

    QAT codes use the *unrounded* tile scale, as in the exporter. Each group
    is floored before accumulation, then the C float32 Q6 epilogue is applied.
    This is intentionally not enabled in model.forward: the naive broadcasted
    integer implementation is too expensive for the production GPU workload.
    """
    import torch.nn.functional as F
    from experiments.t64_quality.model import fake_quantize_tile_int4
    if x.dtype != torch.float32 or weight.dtype != torch.float32 or weight.ndim != 2:
        raise ValueError('reference requires float32 input and matrix')
    rows, cols = weight.shape
    if rows % 8 or x.shape[-1] != cols or cols == 0:
        raise ValueError('invalid linear geometry')
    torch._assert_async(torch.isfinite(weight).all(), 'nonfinite matrix')
    padded = ((cols + 63) // 64) * 64
    with torch.no_grad():
        w = F.pad(weight.detach(), (0, padded - cols))
        tiles = w.reshape(rows // 8, 8, padded // 64, 64).permute(0, 2, 1, 3)
        original_scale = (tiles.abs().amax(dim=(-2, -1), keepdim=True) / 7.0).clamp_min(1e-8)
        w_codes = (tiles / original_scale).round().clamp(-8, 7)
        scales = (original_scale.squeeze(-1).squeeze(-1) * 32768).round().clamp(1, 32767)
        w_codes = w_codes.permute(0, 2, 1, 3).contiguous().reshape(rows, padded)
        codes, act_scale = act_q13(x.detach())
        codes = F.pad(codes, (0, padded - cols))
        q6 = q6_gemv_codes(codes, w_codes, scales)
        torch._assert_async(((q6 >= -2147483648) & (q6 <= 2147483647)).all(), 'Q6 int32 overflow')
        result = q6.to(torch.float32) * (act_scale / 64.0)
    # Surrogate gradient uses the trainer's INT4 Q15 weight STE.
    surrogate = F.linear(x, fake_quantize_tile_int4(weight, scale_mode='q15'))
    return result + (surrogate - surrogate.detach())
