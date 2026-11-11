"""Hypothetical CPU float selection + fixed selected gate; not deployed."""
import math
import struct
from .fixed_gate import gate_q8


def route_preserving(logits):
    """Unique finite float logits in Q8.8 range -> original ID, integer gate.

    Rounding is nearest-even. Monotonic quantization keeps the original winner
    among quantized maxima, so the selected winner has the same quantized term
    as the max. Equal float maxima are rejected like g3_trained_route. This
    preserves IDs only; the returned Q16 gate is not f32-bit-exact.
    """
    values = tuple(logits)
    if not 1 <= len(values) <= 255 or any(not isinstance(v, float) or not math.isfinite(v) or not -128 <= v <= 32767/256 for v in values):
        raise ValueError('finite representable float logits required')
    # Reproduce the source f32 boundary before comparison and tie checks.
    values = tuple(struct.unpack('>f', struct.pack('>f', v))[0] for v in values)
    if any(not -128 <= v <= 32767/256 for v in values):
        raise ValueError('f32 conversion exceeds Q8.8 range')
    maximum = max(values)
    if values.count(maximum) != 1:
        raise ValueError('equal maxima are rejected')
    index = values.index(maximum)
    _, gate = gate_q8([round(v*256) for v in values])
    return index, gate
