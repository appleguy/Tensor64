"""Replay a linked guest's cache tape, propose a GNU ld layout, and check a relink.

Run from the repository as a module. The layout spec names code/data regions,
each with a GNU ld wildcard anchor, an absolute start and an exclusive end.
The start and end are available placement budgets in the corresponding output
section. The script is emitted for the next link. Pass its resulting ELF and
map with --relinked-elf/--relinked-map to replay all verifiable section moves,
or supply --relinked-tape for a fresh capture. --relink-command runs a linker
wrapper after emitting the script, with its path in T64_LINK_LAYOUT.

A temporal graph is optional per region (line number, line number, weight).
Without it the current tape's reported eviction pairs seed the CP-SAT model.
The replay is the scorer. Colour-model costs are search weights.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from ortools.sat.python import cp_model

from codesign.simulate import line_tape

WIDTH = {"code": 32, "data": 16}
SETS = 512
PHYSICAL = 0x1FFFFFFF
SECTION = re.compile(r"^ (\.[\w.$-]+)(?:\s+(0x[\da-f]+)\s+(0x[\da-f]+)\s+(\S+))?\s*$", re.I)
CONTINUATION = re.compile(r"^\s+(0x[\da-f]+)\s+(0x[\da-f]+)\s+(\S+)\s*$", re.I)
OUTPUT = re.compile(r"^(\.[\w.$-]+)\s+(0x[\da-f]+)\s+(0x[\da-f]+)", re.I)
SELECTOR = re.compile(r"[\w./$+-]+(?::[\w./$+-]+)?")


@dataclass(frozen=True)
class Section:
    output: str
    name: str
    object: str
    address: int
    size: int

    @property
    def key(self):
        return (self.output, self.name, Path(self.object).name)

    @property
    def physical(self):
        return self.address & PHYSICAL

    @property
    def selector(self):
        source = re.sub(r"\(([^()]+)\)$", r":\1", Path(self.object).name)
        if not SELECTOR.fullmatch(source):
            raise ValueError(f"unsupported GNU ld input name {self.object}")
        return f"*{source}({self.name})"


def sections(text):
    rows, outputs = [], {}
    output, pending = None, None
    for line in text.split("Linker script and memory map", 1)[-1].splitlines():
        if match := OUTPUT.match(line):
            output, pending = match[1], None
            outputs[output] = (int(match[2], 16), int(match[3], 16))
        elif match := SECTION.match(line):
            pending = match[1] if match[2] is None else None
            if output and match[2] and int(match[3], 16):
                rows.append(Section(output, match[1], match[4], int(match[2], 16), int(match[3], 16)))
        elif output and pending and (match := CONTINUATION.match(line)):
            if int(match[2], 16):
                rows.append(Section(output, pending, match[3], int(match[1], 16), int(match[2], 16)))
            pending = None
        else:
            pending = None
    return rows, outputs


def eviction_names(rows, pairs, width):
    active = sorted((s.physical, s.physical + s.size, s.selector) for s in rows
                    if (s.address >> 29) in (4, 5) and s.physical < 0x800000)
    starts = [row[0] for row in active]

    def owner(line):
        address = line * width
        index = bisect_right(starts, address) - 1
        return active[index][2] if index >= 0 and address < active[index][1] else f"{address:#x}"

    counts = Counter()
    for a, b, count in pairs:
        counts[tuple(sorted((owner(a), owner(b))))] += count
    return [[a, b, count] for (a, b), count in counts.most_common(10)]


def choose(rows, pairs, *, kind, output, start, end, alignment, max_objects, seconds):
    width = WIDTH[kind]
    if alignment < width or alignment % width or end <= start:
        raise ValueError(f"{kind}: invalid region or alignment")
    candidates = {}
    keys = Counter(s.selector for s in rows)
    output_rows = [s for s in rows if s.output == output]
    for section in output_rows:
        if (keys[section.selector] == 1 and section.address % alignment == 0
                and section.size <= width * SETS and section.name != ".boot"
                and start >> 29 == section.address >> 29
                and not any(neighbor is not section and
                            section.address <= neighbor.address <
                            section.address + -(-section.size // width) * width
                            for neighbor in output_rows)):
            candidates[section.physical // width] = section
    starts = sorted(candidates)

    def owner(line):
        index = bisect_right(starts, line) - 1
        if index < 0:
            return None
        base = starts[index]
        return base if line * width < candidates[base].physical + candidates[base].size else None

    edges, weight = [], Counter()
    for x, y, count in pairs:
        a, b = owner(x), owner(y)
        if a == b or count <= 0:
            continue
        edges.append((x, y, count, a, b))
        weight.update({key: count for key in (a, b) if key is not None})
    selected = [candidates[base] for base, _ in weight.most_common(max_objects)]
    if not selected:
        return [], {"status": "NO_MOVES", "objects": 0}

    model = cp_model.CpModel()
    positions, colours, intervals = {}, {}, []
    anchor = start & PHYSICAL
    line_start = -(-anchor // alignment) * (alignment // width)
    line_limit = ((end - start) + anchor) // width
    for section in selected:
        size = -(-section.size // width)
        if line_start + size > line_limit:
            continue
        base = section.physical // width
        pos = model.new_int_var(line_start, line_limit - size, f"position:{base}")
        scale = alignment // width
        if scale > 1:
            units = model.new_int_var(-(-line_start // scale), (line_limit - size) // scale,
                                      f"aligned:{base}")
            model.add(pos == units * scale)
        colour = model.new_int_var(0, SETS - 1, f"colour:{base}")
        model.add_modulo_equality(colour, pos, SETS)
        positions[base], colours[base] = pos, colour
        intervals.append(model.new_fixed_size_interval_var(pos, size, f"input:{base}"))
    if not positions:
        return [], {"status": "NO_FIT", "objects": 0}
    model.add_no_overlap(intervals)

    tables = defaultdict(Counter)
    for x, y, count, a, b in edges:
        if a in colours and b in colours:
            if a > b:
                x, y, a, b = y, x, b, a
            tables[a, b][((x - a) - (y - b)) % SETS] += count
        elif a in colours:
            tables[a, None][(y - (x - a)) % SETS] += count
        elif b in colours:
            tables[b, None][(x - (y - b)) % SETS] += count

    terms = []
    for (a, b), table in tables.items():
        index = colours[a]
        if b is not None:
            index = model.new_int_var(0, SETS - 1, f"relative:{a}:{b}")
            wrap = model.new_bool_var(f"wrap:{a}:{b}")
            model.add(index == colours[b] - colours[a] + SETS * wrap)
        penalty = model.new_int_var(0, max(table.values()), f"penalty:{a}:{b}")
        model.add_element(index, [table[i] for i in range(SETS)], penalty)
        terms.append(penalty)
    high_water = model.new_int_var(line_start, line_limit, "high_water")
    for interval in intervals:
        model.add(high_water >= interval.end_expr())
    span = line_limit - line_start + 1
    model.minimize(sum(terms) * span + high_water - line_start)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 4
    status = solver.solve(model)
    result = {"status": solver.status_name(status), "objects": len(positions),
              "weight_source_pairs": len(edges)}
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [], result
    moves = [(candidates[base], (start & ~PHYSICAL) + solver.value(pos) * width)
             for base, pos in positions.items()]
    result.update(objective=sum(solver.value(term) for term in terms),
                  bound=int(solver.best_objective_bound) // span,
                  used_bytes=solver.value(high_water) * width - anchor)
    return sorted(moves, key=lambda row: row[1]), result


def replay(tape, work, name, moves=()):
    size = tape.stat().st_size
    if not size or size % 4:
        raise ValueError(f"invalid line tape length: {tape}")
    command = [str(line_tape.program(work)), str(tape)]
    if moves:
        path = work / f"{name}.moves"
        path.write_text("".join(f"{a:x} {b:x} {c:x}\n" for a, b, c in moves))
        command.append(str(path))
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


def check_elf(rows, outputs, header, map_name):
    actual = {}
    for line in header.splitlines():
        fields = line.split()
        if len(fields) >= 7 and fields[0].isdigit():
            actual[fields[1]] = (int(fields[3], 16) & 0xFFFFFFFF, int(fields[2], 16))
    if not rows or not actual or any(actual.get(name) != value
                                      for name, value in outputs.items()
                                      if name in actual and value[1]):
        raise ValueError(f"map does not describe the ELF sections: {map_name}")
    if ".text" not in actual or outputs.get(".text") != actual[".text"]:
        raise ValueError(f"map has no matching ELF .text: {map_name}")



def read_link(elf, map_file, objdump):
    rows, outputs = sections(map_file.read_text())
    header = subprocess.run([objdump, "-h", str(elf)], capture_output=True, text=True, check=True).stdout
    check_elf(rows, outputs, header, map_file)
    return rows, outputs


def relink_moves(old, new, proposed):
    counts = Counter(section.key for section in old)
    new_counts = Counter(section.key for section in new)
    by_key = {section.key: section for section in new}
    moves, warnings = [], []
    for section in old:
        current = by_key.get(section.key)
        if not 0x80000000 <= section.address < 0x80800000:
            continue
        if counts[section.key] > 1 or new_counts[section.key] != 1 or current.size != section.size:
            warnings.append(f"unmatched input {section.key}")
        elif section.address != current.address:
            if (section.address - current.address) % 32:
                warnings.append(f"changed cache-line offset {section.key}")
            else:
                moves.append((section.physical, section.physical + section.size, current.physical))
    for section, address in proposed:
        current = by_key.get(section.key)
        if current is None or current.address != address:
            warnings.append(f"linker did not place {section.key} at {address:#x}")
    return moves, warnings


def emit(script, anchor, moves):
    if len(re.findall(r"(?m)^[ \t]*" + re.escape(anchor) + r"[ \t]*$", script)) != 1:
        raise ValueError(f"GNU ld script must contain one line matching {anchor!r}")
    placement = []
    for section, address in moves:
        placement.extend((f"    . = ABSOLUTE({address:#x});", f"    {section.selector}",
                          f'    ASSERT(ABSOLUTE(.) == {address + section.size:#x}, '
                          f'"cache layout: {section.selector} size or alignment");'))
    return re.sub(r"(?m)^([ \t]*" + re.escape(anchor) + r"[ \t]*)$",
                  lambda match: "\n".join([*placement, match[1]]), script)



def proposal_collisions(old, proposed):
    """Reject replay projections that alias moved and stationary cache lines."""
    moved = {section for section, _ in proposed}
    ranges = [(section, section.physical) for section in old if section not in moved
              and 0x80000000 <= section.address < 0x80800000]
    targets = [(section, address & PHYSICAL) for section, address in proposed]
    warnings = []
    for index, (section, address) in enumerate(targets):
        first, end = address // 32, -(-(address + section.size) // 32)
        for other, other_address in [*ranges, *targets[:index]]:
            if first < -(-(other_address + other.size) // 32) and other_address // 32 < end:
                warnings.append(f"{section.selector} at {address:#x} aliases {other.selector}")
    return warnings



def cache_cost(replayed, table):
    parts = []
    for part in replayed["parts"]:
        work, wait = line_tape.price(part, table)
        parts.append({"work_ms": work, "wait_ms": wait})
    return parts

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("map", type=Path)
    parser.add_argument("tape", type=Path)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--objdump", default="mips64-elf-objdump")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--prices", type=Path, help="console JSON containing layout_prices")
    parser.add_argument("--relinked-elf", type=Path)
    parser.add_argument("--relinked-map", type=Path)
    parser.add_argument("--relinked-tape", type=Path)
    parser.add_argument("--relink-command", help="linker wrapper argv, shell quoting supported")
    args = parser.parse_args()
    if bool(args.relinked_elf) != bool(args.relinked_map):
        parser.error("provide both --relinked-elf and --relinked-map")
    if (args.relinked_tape or args.relink_command) and not args.relinked_elf:
        parser.error("a relink command or tape needs --relinked-elf and --relinked-map")
    args.out.mkdir(parents=True, exist_ok=True)
    old, outputs = read_link(args.elf, args.map, args.objdump)
    original = replay(args.tape, args.out, "original")
    spec = json.loads(args.spec.read_text())
    script = args.script.read_text()
    proposed, regions = [], {}
    for region_name, region in spec.items():
        kind = region.get("kind", region_name)
        pairs = original[f"{kind}_pairs"]
        graph = region.get("temporal_graph")
        weights = pairs if graph is None else [
            tuple(map(int, row.split())) for row in (args.spec.parent / graph).read_text().splitlines()
            if row.strip()]
        start, end = [int(str(region[key]), 0) for key in ("start", "end")]
        output = region["output"]
        output_start = outputs[output][0]
        if start < output_start:
            raise ValueError(f"{kind}: placement starts below its output section")
        moves, standing = choose(old, weights, kind=kind, output=output, start=start, end=end,
                                 alignment=region.get("alignment", WIDTH[kind]),
                                 max_objects=region.get("max_objects", 12), seconds=args.seconds)
        script = emit(script, region["anchor"], moves)
        regions[region_name] = dict(standing, clashes=eviction_names(old, pairs, WIDTH[kind]),
                             weight_source="eviction pairs" if graph is None else graph)
        proposed.extend(moves)
    layout = args.out / "layout.ld"
    layout.write_text(script)
    if args.relink_command:
        subprocess.run(shlex.split(args.relink_command), check=True,
                       env=dict(os.environ, T64_LINK_LAYOUT=str(layout.resolve())))
    linked = None
    if args.relinked_elf:
        new, _ = read_link(args.relinked_elf, args.relinked_map, args.objdump)
        moves, warnings = relink_moves(old, new, proposed)
        linked = {"warnings": warnings, "translated_sections": len(moves),
                  "source": "fresh tape" if args.relinked_tape else "remapped original tape",
                  "replay": replay(args.relinked_tape or args.tape, args.out, "relinked",
                                   () if args.relinked_tape else moves)}
    predicted = [(s.physical, s.physical + s.size, address & PHYSICAL) for s, address in proposed]
    warnings = proposal_collisions(old, proposed)
    result = {"original": original, "regions": regions, "proposal_warnings": warnings, "moves": [
        {"section": s.name, "object": s.object, "old": s.address, "new": address, "bytes": s.size}
        for s, address in proposed],
              "proposal": None if warnings else replay(args.tape, args.out, "proposal", predicted),
        "relinked": linked}
    if args.prices:
        table = json.loads(args.prices.read_text())["layout_prices"]
        result["cost"] = {name: cache_cost(result[name], table)
                          for name in ("original", "proposal") if result[name] is not None}
        if linked is not None:
            result["cost"]["relinked"] = cache_cost(linked["replay"], table)
    (args.out / "clashes.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
