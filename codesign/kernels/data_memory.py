"""Possible data-memory layouts of every RSP program, with bytes and time, and the exact best use of the 4 KB over a known order.

A layout: dict(name, bytes, us, standing, stays={data: bytes}, built). bytes holds everything a launch needs, stays included.
stays names data a later launch of the same program can find in place; without it the launch loads that data again, which
is part of us. Only the built layout has a measured time. The others are formulas:
  one page    the arithmetic waits for every page, so the transfers are added
  half pages  twice the transfers, each with its fixed cost, and one more turn of the page loop
"""
from itertools import chain, combinations, groupby

import costs
import formula
import programs

ROOM = programs.DMEM
TURN = 0.5      # us for one more turn of a page loop: about 30 RSP instructions, counted in the built loops. Not measured.


def streamed(name, us, standing, moved):
    """Layouts of a program that streams pages. us: the built launch. moved: bytes that stream through in it."""
    row = programs.program(name)
    whole = programs.built(name)["bytes"]
    page, count, taken = row["stream"]
    stays = dict(row["stays"])
    pages = -(-moved // page)
    extra = taken - page
    found = [dict(name=f"{count} pages of {page} B", bytes=whole, us=us, standing=standing, stays=stays, built=True)]
    for size in (page, page // 2):
        turns = pages * (page // size)
        again = turns * formula.dma(size) - pages * formula.dma(page) + (turns - pages) * TURN
        for have in (2, 1):
            if size == page and have == count:
                continue
            time = us + again + (turns * formula.dma(size) if have == 1 and count == 2 else 0.)
            found.append(dict(name=f"{have} page{'s' * (have > 1)} of {size} B", bytes=whole - count * taken + have * (size + extra),
                              us=round(time, 2), standing="formula", stays=stays, built=False))
    return useful(found)


def fixed(name, us, standing):
    """A program with one layout: everything in place at once."""
    row = programs.program(name)
    return [dict(name="as built", bytes=programs.built(name)["bytes"], us=us, standing=standing, stays=dict(row.get("stays", ())), built=True)]


def matrix(rows, columns, bits, positions, built=None):
    """Layouts of one matrix launch. built: (us, standing) of the built program for this launch: two pages of 32 rows, three positions held."""
    found = []
    for row in programs.matrix_layouts(rows, columns, bits, positions):
        whole = row["input_slice"] == columns and row["positions_held"] >= positions
        found.append(dict(name=f"{row['weight_buffers']} page{'s' * (row['weight_buffers'] > 1)} of {row['rows_a_tile']} rows, {row['positions_held']} held, "
                               f"slices of {row['input_slice']}, {row['order']}",
                          bytes=row["bytes"], us=row["us"], standing="formula", stays={"input": 2 * columns * positions} if whole else {}, built=False))
    if built:
        found.append(dict(name="as built", bytes=4096, us=built[0], standing=built[1], stays={}, built=True))
    return useful(found)


def useful(found):
    """Without the layouts that another one beats in bytes, time and bytes held for later. The built one always stays."""
    for row in found:
        if row["bytes"] > ROOM:
            row["refused"] = f"{row['bytes']} B is more than {ROOM}"
    good = [row for row in found if "refused" not in row]

    def beaten(row):
        return any(other is not row and other["bytes"] <= row["bytes"] and other["us"] <= row["us"]
                   and sum(other["stays"].values()) >= sum(row["stays"].values())
                   and (other["bytes"], other["us"]) != (row["bytes"], row["us"]) for other in good)
    return sorted((row for row in good if row["built"] or not beaten(row)), key=lambda row: row["bytes"])


def sets(names):
    return chain.from_iterable(combinations(sorted(names), n) for n in range(len(names) + 1))


def least_time(order, layouts, room=ROOM):
    """Exact for the order given: (us, [(index, layout name, data found in place)]).

    order: [(program, version of its data, launches in a row)]. Data stays useful only for the same program and version, so a
    new input is a new version; give tables that never change the version None through layouts' stays as (data, True).
    """
    for name, rows in layouts.items():
        for row in rows:
            if row["bytes"] > room:
                raise ValueError(f"{name}, {row['name']}: {row['bytes']} B is more than {room}")
        if not rows:
            raise ValueError(f"{name}: no layout fits")
    states = {frozenset(): (0., None)}
    for index, (name, version, times) in enumerate(order):
        found = {}
        for held, (us, path) in states.items():
            for row in layouts[name]:
                mine = {(name, version, data, size) for data, size in row["stays"].items()}
                here = held & mine
                first = row["us"] - sum(formula.dma(key[3]) for key in here)
                later = row["us"] - sum(formula.dma(key[3]) for key in mine)
                cost = us + first + (times - 1) * later
                space = room - row["bytes"]
                for kept in sets(held - mine):
                    if sum(key[3] for key in kept) > space:
                        continue
                    after = frozenset(kept) | frozenset(mine)
                    if after not in found or cost < found[after][0]:
                        found[after] = cost, (index, row["name"], tuple(sorted(key[2] for key in here)), path)
        states = found
    us, path = min(states.values(), key=lambda state: state[0])
    steps = []
    while path:
        *step, path = path
        steps.append(tuple(step))
    return us, steps[::-1]


def table():
    """Every program with its layouts at the shapes the library has timed."""
    def timed(name):
        row = costs.table()[name]
        return *costs.cost(name), sum(size for _, _, way, size in row.get("transfers") or () if way == "load")
    out = {}
    for program, cost, streamed_bytes in (
            ("router 36x512", "router 36x512", 36 * 1024), ("router 24x768", "router 24x768", 36 * 1024), ("word scan, 8 bits", "q8 word scan 128x512, no exact sums", 128 * 544),
            ("scan first pass", "scan first pass 256x512", 32 * 1152), ("scan second pass", "scan second pass 128x512", 128 * 544),
            ("attention score", "attention score 4 queries, 128 positions", 16 * 1056), ("attention, V6", "attention-score-long", 12 * 512),
            ("q4 pair", "q4-24-pair", 24 * 1152), ("q4 single", "q4-24-single", 24 * 1152), ("q6", "q6-down-slab1", 14 * 768), ("q8 value", "attention-q8-v-projection", 24 * 1024)):
        us, standing, _ = timed(cost)
        out[program] = streamed(program, us, standing, streamed_bytes)
    for program, cost in (("activation", "gated SiLU and Q12 input, 384 columns"), ("attention prepare", "attention query prepare, 4 heads x 64 features"),
                          ("attention append", "attention K/V append, 64 features, capacity 128"), ("attention weights", "attention softmax weights, 4 queries, 128 positions"),
                          ("attention values", "attention weighted values, 4 queries x 64 features, 128 positions"), ("attention code", "attention Q12 coding, 4 queries x 64 features")):
        out[program] = fixed(program, *timed(cost)[:2])
    out["activation, V6 tables"] = fixed("activation, V6 tables", 73.87, "console, scaled from 512 values")
    block = costs.cost("q8 matrix 384x512, 1 positions")
    out["q8 matrix 384x512, 1 position"] = matrix(384, 512, 8, 1, block)
    out["q8 matrix 384x512, 3 positions"] = matrix(384, 512, 8, 3, costs.cost("q8 matrix 384x512, 3 positions"))
    return out


if __name__ == "__main__":
    for name, rows in table().items():
        print(name)
        for row in rows:
            print(f"   {row['bytes']:5} B {row['us']:9.2f} us  {row['standing']:12.12} {'built ' if row['built'] else '      '} {row['name']}; stays {row['stays']}")
