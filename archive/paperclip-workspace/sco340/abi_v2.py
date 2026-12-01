"""SCO-340 HOST primitives, not a complete deployment interpreter."""
import math
import numpy as np

# Chosen before running the CE audit, in binary32 router-logit units.
ROUTE_MARGIN_EPSILON = 0.01

def route_top1(logits):
    """Strict comparison selects the lowest expert ID on an exact tie.

    The margin is diagnostic only: never force a reference route or alter a
    prediction because its margin is small.
    """
    values = np.asarray(logits, dtype=np.float32)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('finite one-dimensional logits with at least two experts required')
    winner = 0
    for i in range(1, len(values)):
        if values[i] > values[winner]:
            winner = i
    runner = max(float(values[i]) for i in range(len(values)) if i != winner)
    return winner, float(np.float32(values[winner] - np.float32(runner)))
