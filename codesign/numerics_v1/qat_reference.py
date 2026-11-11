"""CPU PyTorch integer candidate, not a trainable QAT layer or deployed ABI."""
import math
import torch
from .gate_table import EXP_Q24


def _vector(x, low, high, limit):
    if not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype not in (torch.int16, torch.int32, torch.int64) or x.ndim != 1 or not 1 <= x.numel() <= limit:
        raise ValueError('invalid CPU integer vector')
    x = x.to(torch.int64)
    if bool(((x < low) | (x > high)).any()):
        raise ValueError('code out of range')
    return x


def _terms(x):
    delta = x.max() - x
    index = delta.clamp(max=4096) // 16
    frac = delta.clamp(max=4096) % 16
    table = torch.tensor(EXP_Q24, dtype=torch.int64)
    terms = ((16-frac)*table[index] + frac*table[(index+1).clamp(max=256)] + 8)//16
    return torch.where(delta <= 4096, terms, 0)


def router_gate(x):
    x = _vector(x, -32768, 32767, 255)
    terms = _terms(x)
    total = int(terms.sum())
    return int(x.argmax()), ((1 << 40) + total//2)//total


def attention_softmax(x):
    x = _vector(x, -32768, 32767, 255)
    terms = _terms(x)
    total = terms.sum()
    return (terms*65536 + total//2)//total


def rms512(x, epsilon_sum):
    x = _vector(x, -2047, 2047, 512)
    if x.numel()!=512 or type(epsilon_sum) is not int or not 0 <= epsilon_sum <= 0x7fffffff:
        raise ValueError('invalid RMS inputs')
    total = int((x*x).sum()) + epsilon_sum
    if total > 0xffffffff:
        raise ValueError('RMS accumulator overflow')
    root = max(1, math.isqrt(total << 32))
    return x.sign() * ((x.abs()*97184015999 + root//2)//root)


def sampler(q, seen):
    q = _vector(q, -2147483648, 2147483647, 16384)
    if not isinstance(seen, torch.Tensor) or seen.device.type != 'cpu' or seen.dtype != torch.bool or seen.shape != q.shape:
        raise ValueError('invalid seen bitmap')
    factors = torch.where(seen, torch.where(q>0, 100, 169), 130)
    return int((q*factors).argmax())
