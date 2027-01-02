"""Ordered CPU accesses and DMA streams for the SystemC memory board.

See detail/README.md for the job contract. All addresses and time are physical
bytes and integer picoseconds. Only the CPU list order determines cache state.
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import subprocess

PROFILE = Path(__file__).resolve().parent.parent / "detail" / "event-console.json"


def console():
    """The console's memory as measured so far: the first profile with the RSP's turns as probe 9 found them."""
    machine, newer = (json.loads(PROFILE.with_name(name).read_text()) for name in (PROFILE.name, "event-console-9.json"))
    machine["detail"]["rdram"]["rsp_timing"] = newer["rsp_timing"]
    machine["cache"]["read_return"] = newer["read_return_ps"]
    return machine


def simulate(jobs, *, binary, machine=PROFILE, prepare=()):
    """Return per-job edges, wait/service times, and cache traffic counts."""
    return _batch(({"jobs": list(jobs), "prepare": list(prepare)},), binary, machine)[0]


def _batch(workloads, binary, machine):
    if isinstance(machine, (str, Path)):
        machine = json.loads(Path(machine).read_text())
    data = "".join(json.dumps({"work": work, "machine": machine}, separators=(",", ":")) + "\n"
                   for work in workloads)
    run = subprocess.run([str(Path(binary).resolve())], input=data, text=True, capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr.strip())
    return [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]


def walk(*arrays, count, step_ps=0):
    """Interleave (op, base, width, stride) operands for each iteration.

    Width is the actual accessed byte count. Use stride=0 for a scalar.
    Each iteration starts after step_ps in-cache time and emits accesses in
    operand order. For nested loops, concatenate walks in execution order.
    """
    if count < 0 or step_ps < 0:
        raise ValueError("negative walk length or time")
    for i in range(count):
        delay = step_ps
        for op, base, width, stride in arrays:
            left = width
            address = base + i * stride
            if address < 0 or width < 1 or op not in {"fetch", "read", "write"}:
                raise ValueError("invalid walk operand")
            line = 32 if op == "fetch" else 16
            while left:
                piece = min(left, line - address % line)
                yield {"op": op, "address": address, "bytes": piece, "before_ps": delay}
                address += piece
                left -= piece
                delay = 0


def _overlaps(line, ranges):
    return any(base < line + 16 and line < base + size for base, size in ranges)


def create_dirty_variant(job, *, writable, live=()):
    """Suggest CACHE 0x0d before proven whole-line first overwrites.

    writable/live contain (address, byte count). The whole physical line must
    belong to writable storage. A read, reassignment of its direct-mapped set,
    or explicit CACHE operation before full coverage ends the proof.
    """
    candidate = {}
    seen = set()
    insert = {}
    writable, live = tuple(writable), tuple(live)
    events = list(job["events"])
    protected = {event["address"] & -16 for event in events
                 if (event.get("index_address", event["address"]) ^ event["address"]) & 0x1000}
    for event in events:
        if event["op"] == "fetch":
            line = event["address"] & -32
            protected.update((line, line + 16))
    for i, event in enumerate(events):
        op = event["op"]
        if op == "cache":
            # An explicit setup or coherence phase changes what first-touch
            # means. Keep automatic edits before that phase.
            break
        if op == "fetch":
            continue
        address = event["address"]
        line = address & -16
        index = (event.get("index_address", address) // 16) % 512
        prior = candidate.get(index)
        if prior and (op != "write" or prior[0] != line):
            candidate.pop(index)
            prior = None
        if line not in seen and op == "write" and index == line // 16 % 512:
            owned = any(base <= line and line + 16 <= base + size for base, size in writable)
            if owned and line not in protected and not _overlaps(line, live):
                prior = line, i, 0
        seen.add(line)
        if not prior:
            continue
        _, first, mask = prior
        size = event.get("bytes")
        if size is None or not 0 < size <= 16 - address % 16:
            candidate.pop(index, None)
            continue
        mask |= ((1 << size) - 1) << (address % 16)
        if mask == 0xFFFF:
            insert[first] = line
            candidate.pop(index, None)
        else:
            candidate[index] = (line, first, mask)
    output = []
    for i, event in enumerate(events):
        if i in insert:
            output.append({"op": "cache", "address": insert[i], "opcode": 0x0D,
                           "before_ps": event.get("before_ps", 0)})
            event = dict(event, before_ps=0)
        output.append(event)
    return dict(job, events=output), tuple(insert.values())


def cache_choices(job, *, writable, binary, live=(), beside=(), machine=PROFILE, prepare=()):
    """Return the original and proposed jobs and both simulated timings."""
    beside = list(beside)
    prepare = list(prepare)
    dma_ranges = ((part["address"], part["bytes"]) for other in beside
                  for part in other.get("transfers", ()))
    modified, lines = create_dirty_variant(job, writable=writable, live=(*live, *dma_ranges))
    workload = ({"jobs": [cpu, *beside], "prepare": prepare} for cpu in (job, modified))
    before, after = _batch(workload, binary, machine)
    return {"original": job, "create_dirty": modified, "inserted_lines": lines,
            "original_timing": before[job["id"]], "create_dirty_timing": after[job["id"]]}


def load_table(job, *, rsp, cartridge, binary, machine=PROFILE, prepare=()):
    """Cross named RSP and cartridge load cases with the same foreground job.

    Each axis maps a label to a list of DMA jobs, including an empty list for
    no load. A label can encode rate, stride, phase or chip placement.
    """
    axes = list(product(rsp, cartridge))
    prepare = list(prepare)
    workloads = ({"jobs": [job, *rsp[sp], *cartridge[pi]], "prepare": prepare}
                 for sp, pi in axes)
    results = _batch(workloads, binary, machine)
    return [{"rsp": sp, "cartridge": pi, **result[job["id"]],
             "duration_ps": result[job["id"]]["end_ps"] - result[job["id"]]["start_ps"]}
            for (sp, pi), result in zip(axes, results, strict=True)]
