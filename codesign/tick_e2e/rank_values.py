"""Marginal traffic avoided by retaining each observed prompt rank.

Inputs are completed calibration requests. An item supplies one layer, a
sequence of prompt routes, and an iterable of subsequent demand sets. The
weight per hit can be in bytes or measured service ticks at the caller's choice.
"""
from collections import Counter


def prompt_order(routes):
    counts = Counter(expert for route in routes for expert in route)
    return sorted(counts, key=lambda e: (-counts[e], e))


def marginal_values(widths, cost, requests):
    """A prefix solver can consume these values directly, including zeroes."""
    values = {layer: [0] * width for layer, width in widths.items()}
    for layer, prompt, decode in requests:
        if layer not in values:
            raise ValueError("calibration layer not in model")
        order = prompt_order(prompt)
        reuse = Counter(expert for step in decode for expert in set(step))
        width = widths[layer]
        if any(type(e) is not int or not 0 <= e < width for e in (*order, *reuse)):
            raise ValueError("calibration expert outside the declared layer")
        for rank, expert in enumerate(order):
            values[layer][rank] += reuse[expert] * cost[layer]
    return values


# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
