"""Assign physical buffer addresses after the scheduler fixes lifetimes.

priced.json supplies memory spaces {base, capacity, alignment, reserved}
and buffers {space, bytes, alignment?, address?, writer, readers,
release_after?, outgoing?}. A buffer's optional address is fixed. A plan
supplies solved buffers {name: {space, bytes, start, end, ...}}, or jobs
{id: {start, end}} and finish with the priced buffer definitions. A plan
may supply lifetimes {name: {start, end}} explicitly. Priced buffer
metadata may add alignment, fixed addresses and allowed windows. All intervals are
half-open. Buffer and reservation addresses are in their declared space.
"""
from __future__ import annotations

import argparse
import json
from math import lcm
from pathlib import Path

from ortools.sat.python import cp_model


def integer(value):
    if isinstance(value, str):
        return int(value, 0)
    if type(value) is not int:
        raise ValueError(f"expected an integer, got {value!r}")
    return value


def lifetimes(plan, buffers):
    if "lifetimes" in plan:
        return plan["lifetimes"]
    if "buffers" in plan:
        return {name: {"start": row["start"], "end": row["end"]}
                for name, row in plan["buffers"].items()}
    jobs = plan["jobs"]
    result = {}
    for name, row in buffers.items():
        writer = row.get("writer")
        if writer is not None and writer not in jobs:
            continue
        readers = set(row.get("readers", ())) | set(row.get("release_after", ()))
        ends = [jobs[reader]["end"] for reader in readers if reader in jobs]
        if writer is not None:
            ends.append(jobs[writer]["end"])
        if row.get("outgoing"):
            ends.append(plan["finish"])
        if ends:
            result[name] = {"start": jobs[writer]["start"] if writer else 0, "end": max(ends)}
    return result


def pack(space, spec, rows, seconds=30, workers=4):
    base, capacity = integer(spec["base"]), integer(spec["capacity"])
    default_alignment = integer(spec["alignment"])
    if base < 0 or capacity <= 0 or default_alignment <= 0:
        raise ValueError(f"{space}: invalid memory space")
    ceiling = base + capacity
    apertures = [(integer(lo), integer(hi))
                 for lo, hi in spec.get("windows", [(base, ceiling)])]
    model = cp_model.CpModel()
    time_intervals, address_intervals = [], []
    result = {}
    for name, size, alignment, fixed, first, last, windows in rows:
        if not (0 < size <= capacity and alignment > 0 and 0 <= first < last):
            raise ValueError(f"{space}: invalid size, alignment or lifetime for {name}")
        intervals = []
        allowed = [(integer(lo), integer(hi)) for lo, hi in windows] if windows is not None else apertures
        for low, high in allowed:
            for aperture_low, aperture_high in apertures:
                first_unit = -(-max(base, low, aperture_low) // alignment)
                last_unit = (min(ceiling, high, aperture_high) - size) // alignment
                if first_unit <= last_unit:
                    intervals.append([first_unit, last_unit])
        if not intervals or (fixed is not None and
                             (fixed % alignment or not any(
                                 lo <= fixed // alignment <= hi for lo, hi in intervals))):
            raise ValueError(f"{space}: {name} does not fit at its required alignment/address")
        if fixed is None:
            units = model.new_int_var_from_domain(cp_model.Domain.from_intervals(intervals), name)
            address = units * alignment
        else:
            address = fixed
        result[name] = address
        time_intervals.append(model.new_fixed_size_interval_var(first, last - first, f"{name}:time"))
        address_intervals.append(model.new_fixed_size_interval_var(address, size, f"{name}:address"))
    finish = max(row[5] for row in rows)
    ranges = []
    for index, reserved in enumerate(spec.get("reserved", ())):
        address, size = integer(reserved["address"]), integer(reserved["bytes"])
        if not (base <= address < address + size <= ceiling):
            raise ValueError(f"{space}: reservation {index} is outside the memory space")
        ranges.append((address, address + size))
    merged = []
    for first, last in sorted(ranges):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(last, merged[-1][1]))
        else:
            merged.append((first, last))
    for index, (first, last) in enumerate(merged):
        time_intervals.append(model.new_fixed_size_interval_var(0, finish, f"reserved:{index}:time"))
        address_intervals.append(model.new_fixed_size_interval_var(first, last - first,
                                                                    f"reserved:{index}:address"))
    model.add_no_overlap_2d(time_intervals, address_intervals)
    high_water = model.new_int_var(base, ceiling, "high_water")
    model.add_max_equality(high_water, [result[name] + size for name, size, *_ in rows])
    model.minimize(high_water)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = workers
    status = solver.solve(model)
    standing = solver.status_name(status)
    if status == cp_model.INFEASIBLE:
        raise ValueError(f"{space}: buffers do not fit in {capacity} bytes")
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError(f"{space}: fit was not established ({standing})")
    values = {name: solver.value(address) for name, address in result.items()}
    return values, {"status": standing, "high_water": solver.value(high_water),
                    "bound": round(solver.best_objective_bound)}


def slots(rows, size, count):
    """{name: address} for blocks that each take one of `count` equal slots, the lowest free one. rows: {name: row with start and end}."""
    from heapq import heappop, heappush
    free, used, found = list(range(count)), [], {}
    for name, row in sorted(rows.items(), key=lambda item: (item[1]["start"], item[1]["end"])):
        while used and used[0][0] <= row["start"]:
            heappush(free, heappop(used)[1])
        if not free:
            raise ValueError(f"more than {count} slots in use at {row['start']}")
        found[name] = (at := heappop(free)) * size
        heappush(used, (row["end"], at))
    return found


def assign(plan, priced, seconds=30, workers=4):
    spaces = priced["memory"]
    definitions = priced.get("buffers", {})
    buffers = ({name: {**definitions.get(name, {}), **row}
                for name, row in plan["buffers"].items()}
               if "buffers" in plan else definitions)
    times = lifetimes(plan, buffers)
    rows = {space: [] for space in spaces}
    output = {"spaces": {}, "buffers": {}}
    for name, time in times.items():
        row = buffers[name]
        space = row["space"]
        size = integer(row["bytes"])
        required = integer(row.get("alignment", 1))
        minimum = integer(spaces[space]["alignment"])
        if required <= 0 or minimum <= 0:
            raise ValueError(f"{space}: invalid alignment for {name}")
        alignment = lcm(required, minimum)
        fixed = None if row.get("address") is None else integer(row["address"])
        first, last = integer(time["start"]), integer(time["end"])
        windows = row.get("windows")
        rows[space].append((name, size, alignment, fixed, first, last, windows))
        output["buffers"][name] = dict(space=space, bytes=size, alignment=alignment,
                                       start=first, end=last)
    for space, items in rows.items():
        if items:
            addresses, standing = pack(space, spaces[space], items, seconds, workers)
            output["spaces"][space] = standing
            for name, address in addresses.items():
                output["buffers"][name]["address"] = address
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("priced", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        result = assign(json.loads(args.plan.read_text()), json.loads(args.priced.read_text()),
                        args.seconds, args.workers)
    except (ValueError, KeyError) as error:
        parser.exit(2, f"addresses: {error}\n")
    (args.out or args.plan.with_name("addresses.json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
