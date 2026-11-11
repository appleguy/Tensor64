"""Q6 dot epilogue integer candidate and explicit CPU PyTorch STE adapter."""
import torch


def epilogue_q16(dots, scale_q31):
    if not isinstance(dots, torch.Tensor) or dots.device.type != 'cpu' or dots.dtype not in (torch.int32, torch.int64) or dots.ndim != 1 or not dots.numel():
        raise ValueError('expected nonempty CPU s32 vector')
    if type(scale_q31) is not int or not 0 <= scale_q31 <= 0x7fffffff:
        raise ValueError('expected unsigned Q0.31 scale')
    dots = dots.to(torch.int64)
    if bool(((dots < -2147483648) | (dots > 2147483647)).any()):
        raise ValueError('dot exceeds s32')
    product = dots * scale_q31
    result = product.sign() * ((product.abs() + (1 << 20)) >> 21)
    if bool(((result < -2147483648) | (result > 2147483647)).any()):
        raise ValueError('Q16.16 output overflows s32')
    return result


def fake_quant(dots, scale):
    """Forward is integer Q16; backward is float derivative with respect to scale."""
    if not isinstance(scale, torch.Tensor) or scale.device.type != 'cpu' or scale.dtype != torch.float32 or scale.ndim != 0 or not torch.isfinite(scale) or not 0 <= float(scale.detach()) < 1:
        raise ValueError('expected CPU float32 scale in [0,1)')
    raw = round(float(scale.detach()) * 2**31)
    exact = epilogue_q16(dots, raw).to(torch.float32) / 65536
    surrogate = dots.to(torch.float32) * (scale / 64)
    return exact + (surrogate - surrogate.detach())
