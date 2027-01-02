"""Prices for kernels nobody has written or timed yet. Every answer is labelled "formula" and says what it rests on.

price(kernel, positions) -> {"pass": [low, middle, high], "position": [...], "past": [...], "standing", "basis", "plan"}
Microseconds of RSP time: once a pass, for every position, and for every position times each earlier one.
A console or event price always wins over these; costs.json never holds one of them.

Matrices: rates come from library rows; the loop order inside RSP data memory is searched, every option tried.
Other kernels: instructions counted by hand for each group of 8 values. Low is 3/4 of the count, high is twice it.
"""
from functools import lru_cache
import re

import costs

CLOCK = 62.5                                      # RSP cycles a microsecond
ROOM = 4096 - 384                                 # data memory left beside constants and launch words
LOW, HIGH = .75, 2.
# One stored weight -> 8 bits, ns. 6: V6's six-bit launch less a Q8 position; 4: V6's single and pair launches; 5: taken as 6.
UNPACK = {8: 0., 6: 3.04, 5: 3.04, 4: 1.46}
SUM_CYCLES = 1.5                                  # one 32-bit sum to a scaled 16-bit value
SCAN = "q8 word scan 128x512, no exact sums"

# kernel text -> (cycles for each 8 values, cycles once a position)
COUNTED = {"add": (8, 20), "multiply": (8, 20), "norm": (15, 80), "norm, gated by head": (43, 80), "silu and multiply": (30, 20),
           "sigmoid gate": (28, 20), "norm and rotate": (25, 80), "table row": (8, 20),
           "gate by head": (10, 20), "add first value": (8, 20), "gated table residual": (30, 20)}
STEP_CELL, STEP_VALUE = 18, 120                   # recurrent step: each 8 state cells; each 8 values of its six inputs
PAST_PAIR, PAST_HEAD = 3, 8                       # attention: each 8 products with an earlier position; softmax a head


def dma(size):
    """One RSP memory transfer, as the event simulator times it."""
    return ((375 * size + 815) // 816 + 24) / 187.5


@lru_cache(None)
def matrix_rates():
    """(ns a weight to bring it in, ns a weight and position), from Q8 launches of one and three positions."""
    one, three = (costs.cost(f"q8 matrix 384x512, {n} positions")[0] * 1000 / (384 * 512) for n in (1, 3))
    each = (three - one) / 2
    return one - each, each


def matrix_layouts(rows, columns, bits, positions, held=None, buffers=(2,)):
    """Every loop order that fits data memory: (us, plan). plan["bytes"] is the data memory it needs, constants included.

    Weights stream through in pieces of `tile` rows x 32. The kernel keeps `held` positions of an input slice. If the
    slice is not the whole input, either unfinished sums leave and return, or input slices are read again for each tile.
    One weight buffer instead of two saves its bytes, and the arithmetic then waits for every weight transfer.
    """
    bring, each = matrix_rates()
    for tile in (8, 16, 32, 64):
        for share in ([held] if held else range(1, positions + 1)):
            for count in buffers:
                page = tile * 32 * bits // 8
                fixed = (count * tile * 32 if count > 1 else page) + (page if bits < 8 and count > 1 else 0) + 4 * tile * share
                slices = [s for s in {columns, *range(32, columns, 32)} if fixed + 2 * s * share <= ROOM]
                for piece in slices:
                    tiles, cuts = -(-rows // tile), -(-columns // piece)
                    loads = -(-positions // share)
                    keep = {"whole input": loads * dma(2 * columns * share)} if cuts == 1 else {
                        "sums leave": loads * cuts * (dma(2 * piece * share) + 2 * tiles * dma(4 * tile * share)),
                        "inputs again": loads * cuts * tiles * dma(2 * piece * share)}
                    waits = loads * tiles * (columns // 32) * dma(page) if count == 1 else 0.
                    for order, moved in keep.items():
                        us = (loads * rows * columns * (bring * bits / 8 + UNPACK[bits]) / 1000
                              + positions * rows * columns * each / 1000 + moved + waits + positions * rows * SUM_CYCLES / CLOCK)
                        yield us, dict(rows_a_tile=tile, positions_held=share, input_slice=piece, order=order,
                                       weight_buffers=count, bytes=fixed + 2 * piece * share + 4096 - ROOM)


def matrix(rows, columns, bits, positions, held=None):
    """The fastest loop order that fits data memory: (us, plan). held fixes how many positions share one weight load."""
    us, plan = min(matrix_layouts(rows, columns, bits, positions, held), key=lambda row: row[0])
    return us, {key: value for key, value in plan.items() if key not in ("weight_buffers", "bytes")}


def spread(us):
    return [us * LOW, us, us * HIGH]


@lru_cache(None)
def price(kernel, positions=1):
    """Price of one library name, for passes of up to `positions`; None when no formula covers it."""
    if m := re.fullmatch(r"q(\d) (matrix|word scan) (\d+)x(\d+)", kernel):
        bits, rows, columns = int(m[1]), int(m[3]), int(m[4])
        if bits not in UNPACK:
            return None
        if m[2] == "word scan":
            us = (costs.cost(SCAN)[0] * 1000 / (128 * 512) + UNPACK[bits]) * rows * columns / 1000
            fast = matrix(rows, columns, bits, 1)[0]
            return dict({"pass": [fast, us, us * 1.1], "position": [0.] * 3}, standing="formula", plan=None,
                        basis=f"{SCAN}, by weights, plus unpacking; low: as fast as a plain matrix")
        alone, one = matrix(rows, columns, bits, 1)
        many, plan = matrix(rows, columns, bits, positions)
        each = (many - alone) / (positions - 1) if positions > 1 else alone
        # Measured programs run up to 5% over the event price; a better loop may reach 2 ns, 8 products a cycle.
        low = (rows * columns * 2.2 / 1000) / each if positions > 1 else .8
        return dict({key: [us * min(low, 1.), us, us * 1.15] for key, us in (("pass", max(0., alone - each) if positions > 1 else 0.),
                                                                           ("position", each))},
                    standing="formula", plan=dict(many=plan, one=one),
                    basis="Q8 whole-matrix launches by weights, unpacking from V6's launches, loop order searched")
    if m := re.fullmatch(r"coarse word scan (\d+)x(\d+)", kernel):   # V6's head: top 2 bits, 82 bytes for 256 weights
        us = costs.cost("head")[0] / 65536 * int(m[1]) * int(m[2])
        return dict({"pass": [us, us, us * 1.1], "position": [0.] * 3}, standing="formula", plan=None,
                    basis="V6's coarse scan launch (console), by weights")
    if m := re.fullmatch(r"gdn2 step (\d+)x(\d+)", kernel):
        heads, size = int(m[1]), int(m[2])
        part = 2 * size * 8                       # 8 value columns of one head, kept while every position passes
        return dict({"pass": [heads * size // 8 * 2 * dma(part)] * 3,
                     "position": spread((heads * size * size * STEP_CELL + heads * size * STEP_VALUE) / 8 / CLOCK)},
                    standing="formula", plan=dict(state_part_bytes=part, order="each state part over all positions"),
                    basis="counted instructions; state moves once a pass")
    if m := re.fullmatch(r"attention (\d+) heads, (\d+) history heads, (\d+) wide", kernel):
        heads, pairs, size = map(int, m.groups())
        past = (2 * heads * size / 8 * PAST_PAIR + heads * PAST_HEAD) / CLOCK + dma(4 * pairs * size) - dma(0)
        return dict({"pass": [0.] * 3, "position": spread(past + 10.), "past": spread(past)}, standing="formula", plan=None,
                    basis="counted instructions; history read for every position")
    if m := re.fullmatch(r"short convolution (\d+), (\d+) taps", kernel):
        values, taps = int(m[1]), int(m[2])       # a product a tap, then SiLU
        return dict({"pass": [0.] * 3, "position": spread((values / 8 * (23 + 3 * taps) + 20) / CLOCK + .5 * dma(2 * values * taps))},
                    standing="formula", plan=None, basis="counted instructions; half of its transfers not hidden")
    if m := re.fullmatch(r"(\d+) table rows (\d+)", kernel):
        row = price(f"table row {m[2]}", positions)
        return dict(row, position=[int(m[1]) * us for us in row["position"]])
    if m := re.fullmatch(r"(.+?) (\d+)(, gated by head)?", kernel):
        name = m[1] + (m[3] or "")
        if name in COUNTED:
            each, once = COUNTED[name]
            values = int(m[2]) * (3 if name in ("silu and multiply", "add", "sigmoid gate") else 2)
            return dict({"pass": [0.] * 3, "position": spread((int(m[2]) / 8 * each + once) / CLOCK + .5 * dma(2 * values))},
                        standing="formula", plan=None, basis="counted instructions; half of its transfers not hidden")
    return None
