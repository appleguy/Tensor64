"""Experimental CPU fake-quantized QAT adapters, not deployed inference.

Forward uses exact integer reference. Backward is explicitly a straight-through
float surrogate, not the derivative of the discontinuous integer arithmetic.
"""
import torch
from . import qat_reference as integer


def _matrix(x):
    if not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype != torch.float32 or x.ndim != 2 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError('expected finite CPU float32 matrix')


def _q8(x):
    scaled = x * 256
    if bool(((scaled < -32768) | (scaled > 32767)).any()):
        raise ValueError('Q8.8 clipping would occur')
    return torch.round(scaled).to(torch.int64)


def router_gate(logits):
    """Rows of f32 logits -> integer-selected IDs and Q16 gates, STE backward."""
    _matrix(logits)
    if logits.shape[1] > 255:
        raise ValueError('too many experts')
    codes = _q8(logits.detach())
    pairs = [integer.router_gate(row) for row in codes]
    indices = torch.tensor([i for i, _ in pairs], dtype=torch.int64)
    exact = torch.tensor([p for _, p in pairs], dtype=logits.dtype) / 65536
    surrogate = logits.softmax(-1).gather(1, indices[:, None]).squeeze(1)
    return indices, exact + (surrogate-surrogate.detach())


def attention_softmax(scores, mask):
    """Rows of scores with bool valid mask; zero masked output, softmax STE."""
    _matrix(scores)
    if not isinstance(mask, torch.Tensor) or mask.device.type != 'cpu' or mask.dtype != torch.bool or mask.shape != scores.shape or not bool(mask.any(-1).all()) or bool((mask.sum(-1) > 255).any()):
        raise ValueError('invalid attention mask')
    # Masked values are never quantized or included in the denominator.
    exact = torch.zeros_like(scores)
    for row in range(scores.shape[0]):
        q = _q8(scores[row, mask[row]].detach())
        exact[row, mask[row]] = integer.attention_softmax(q).to(scores.dtype) / 65536
    surrogate = scores.masked_fill(~mask, float('-inf')).softmax(-1)
    return exact + (surrogate-surrogate.detach())


def rms512(x, scale, epsilon_sum, weight):
    """Block-s11 RMS intermediate with explicit row scale and epsilon codes."""
    _matrix(x)
    rows = x.shape[0]
    if x.shape[1] != 512 or not isinstance(scale, torch.Tensor) or scale.device.type != 'cpu' or scale.dtype != torch.float32 or scale.shape != (rows,) or not torch.isfinite(scale).all() or not bool((scale > 0).all()):
        raise ValueError('invalid RMS scale')
    if not isinstance(epsilon_sum, torch.Tensor) or epsilon_sum.device.type != 'cpu' or epsilon_sum.dtype != torch.int64 or epsilon_sum.shape != (rows,) or bool(((epsilon_sum < 0) | (epsilon_sum > 0x7fffffff)).any()):
        raise ValueError('invalid RMS epsilon')
    if not isinstance(weight, torch.Tensor) or weight.device.type != 'cpu' or weight.dtype != torch.float32 or weight.shape != (512,) or not torch.isfinite(weight).all():
        raise ValueError('invalid RMS weight')
    # Power-of-two scales are required by the candidate's block format.
    mantissa, _ = torch.frexp(scale)
    if not bool((mantissa == 0.5).all()):
        raise ValueError('scale must be power of two')
    raw = x.detach() / scale[:, None]
    if not torch.isfinite(raw).all() or bool((raw.abs() > 2047).any()):
        raise ValueError('RMS code clipping would occur')
    codes = torch.round(raw).to(torch.int64)
    exact = torch.stack([integer.rms512(q, int(e)) for q, e in zip(codes, epsilon_sum)]).to(x.dtype) / 65536
    # Use the same quantized epsilon in the differentiable float surrogate.
    epsilon = epsilon_sum.to(x.dtype) * scale.square() / 512
    variance = x.square().mean(-1, keepdim=True) + epsilon[:, None]
    if not torch.isfinite(variance).all():
        raise ValueError('RMS float surrogate overflow')
    # Zero vector with zero epsilon has defined integer output zero; choose zero
    # surrogate and gradient there instead of rsqrt(0) NaN.
    safe = variance.clamp_min(torch.finfo(x.dtype).tiny)
    surrogate = torch.where(variance > 0, x * safe.rsqrt(), x * 0)
    return (exact + (surrogate-surrogate.detach())) * weight
