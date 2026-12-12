"""Byte-exact RSP LUV layout. All conversions are performed off-console.

A record contains four 8x64 tiles followed by four big-endian scale words.
For each input pair, LUV reads eight bytes (one per output) in one issue slot.
The exponent stays in the directory for round-trip and audit. It is already
folded into each unsigned scale consumed by the RSP. Never apply it again.
"""
import numpy as np


def _records(n, groups, exponent):
    if n <= 0 or n % 32 or groups <= 0 or exponent not in (0, 1):
        raise ValueError("unsupported LUV record geometry")
    return n // 32


def to_rsp(blob, n, groups, exponent):
    """Convert one canonical PI panel, keeping its byte length and row order."""
    stripes = _records(n, groups, exponent)
    data = np.frombuffer(blob, np.uint8)
    if data.size != stripes * groups * 1032:
        raise ValueError("incorrect LUV panel length")
    split = stripes * groups * 1024
    # BE words store (hi pair, lo pair) for eight independent rows.
    codes = data[:split].reshape(groups, stripes, 4, 16, 8, 2)
    scales = data[split:].view(">u2").reshape(groups, stripes, 4)
    if not np.all((scales > 0) & (scales <= 32767)):
        raise ValueError("invalid canonical Q15 multiplier")
    dst = np.empty((stripes, groups, 1032), np.uint8)
    dst[..., :1024] = codes[..., ::-1].transpose(1, 0, 2, 3, 5, 4).reshape(stripes, groups, 1024)
    dst[..., 1024:].view(">u2")[:] = scales.swapaxes(0, 1) << exponent
    return dst.tobytes()


def from_rsp(blob, n, groups, exponent):
    """Invert a physical panel for the independent canonical decoder."""
    stripes = _records(n, groups, exponent)
    data = np.frombuffer(blob, np.uint8)
    if data.size != stripes * groups * 1032:
        raise ValueError("incorrect physical panel length")
    data = data.reshape(stripes, groups, 1032)
    lanes = data[..., :1024].reshape(stripes, groups, 4, 16, 2, 8)
    words = lanes.transpose(1, 0, 2, 3, 5, 4)[..., ::-1]
    scales = data[..., 1024:].view(">u2")
    if np.any((scales == 0) | (scales > (32767 << exponent)) | ((scales & exponent) != 0)):
        raise ValueError("inconsistent RSP multiplier")
    canonical = (scales.swapaxes(0, 1) >> exponent).astype(">u2")
    return words.tobytes() + canonical.tobytes()
