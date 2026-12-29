"""SIM: cycle-stepped IC/RF/EX/DC/WB, with explicit blocking memory service.

Input is an executed trace, not assembly with guessed branch outcomes. ALU
results forward EX->EX, loads DC->EX. ICB holds RF/IC; DCM holds DC and younger
stages. A single FIFO refill port with DC-before-RF same-cycle priority is a
planning hypothesis, not measured SysAD/RI arbitration. No speculative fetch.
"""
from dataclasses import dataclass, field
from math import inf

from codesign.event_sim.cache_sim import DirectMappedCache
from .parameters import CPUParameters


@dataclass(frozen=True)
class CPUInstruction:
    pc: int
    kind: str = "alu"
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    address: int | None = None
    size: int = 4
    cached: bool = True
    branch_taken: bool = False
    target: int | None = None
    likely: bool = False
    # COP1 latency must be supplied per opcode from its source; never priced as ALU.
    ex_cycles: int | None = None


@dataclass
class CPUResult:
    cycles: int
    retired: int
    occupancy: tuple[tuple[int | None, ...], ...]
    counters: dict[str, int]
    memory_service: tuple[dict, ...]
    stages: tuple[str, ...] = ("IC", "RF", "EX", "DC", "WB")
    evidence: str = "SIM / UNCLEAN / uncalibrated"
    cache_lines: tuple[dict, ...] = ()


@dataclass
class _Flight:
    index: int
    remaining: dict[int, int] = field(default_factory=dict)


def _validate(trace):
    kinds = {"alu", "load", "store", "branch", "mult", "dmult", "div", "ddiv", "fpu", "cache_wb", "cache_inv", "eret"}
    for i, op in enumerate(trace):
        if op.pc < 0 or op.pc % 4 or op.kind not in kinds:
            raise ValueError("invalid PC or unsupported CPU kind")
        if op.kind == "fpu" and (type(op.ex_cycles) is not int or op.ex_cycles < 1):
            raise ValueError("COP1 requires explicit per-opcode EX occupancy")
        if op.kind in {"load", "store", "cache_wb", "cache_inv"}:
            if op.address is None or op.address < 0 or op.size not in {1, 2, 4, 8} or op.address % op.size:
                raise ValueError("aligned memory access required; address exceptions unsupported")
        if op.kind == "branch":
            if i and trace[i-1].kind == "branch":
                raise ValueError("branch in delay slot")
            slot = not (op.likely and not op.branch_taken)
            if slot and (i+1 >= len(trace) or trace[i+1].pc != op.pc+4):
                raise ValueError("executed trace lacks branch delay slot")
            after = i + (2 if slot else 1)
            expected = op.target if op.branch_taken else op.pc+8
            if op.branch_taken and (expected is None or expected % 4):
                raise ValueError("taken branch needs aligned target")
            if after < len(trace) and trace[after].pc != expected:
                raise ValueError("executed trace disagrees with branch outcome/annul")


def simulate_cpu(instructions, parameters=CPUParameters(), *, warm_i=(), warm_d=(), max_cycles=2_000_000,
                 trace_memory=False):
    trace = tuple(instructions)
    _validate(trace)
    icache = DirectMappedCache(16384, 32)
    dcache = DirectMappedCache(8192, 16)
    for address in warm_i:
        icache.access(address)
    for address in warm_d:
        dcache.access(address)
    count = {k: 0 for k in ("i_fills", "d_fills", "dirty_evictions", "load_use", "multicycle", "cache_writebacks", "cache_invalidations", "fpu_use")}
    slots = [None] * 5
    ready = {}
    occupancy, service, cache_lines = [], [], []
    fpu_writers = set()
    bus_free = 0
    issued = retired = cycle = 0

    def transfer(address, size, direction):
        # Resolve direct segments and preserve low physical fixture addresses.
        physical = (address & 0x1fffffff if 0x80000000 <= address < 0xc0000000
                    else address if address < 0x20000000 else None)
        return dict(address=address, physical=physical, size=size, direction=direction)

    def line(f, owner, address, width, hit):
        if trace_memory:
            cache_lines.append(dict(cycle=cycle, index=f.index, pc=trace[f.index].pc,
                                    owner=owner, address=address & -width, size=width, hit=hit))

    def reserve(now, duration, owner, f, transfers):
        nonlocal bus_free
        start = max(now, bus_free) if duration else now
        end = start + duration
        if duration:
            bus_free = end
        entry = dict(request=now, start=start, end=end, owner=owner)
        if trace_memory:
            entry.update(index=f.index, pc=trace[f.index].pc, transfers=transfers)
        if duration or trace_memory:
            service.append(entry)
        return end - now

    def latency(stage, f):
        op = trace[f.index]
        if stage == 1:
            # RF is where the vendor I-cache-busy interlock is detected.
            hit = icache.access(op.pc).hit
            line(f, "I", op.pc, icache.line_bytes, hit)
            if not hit:
                count["i_fills"] += 1
                return 1 + reserve(cycle, parameters.i_fill.point, "I-fill", f,
                                   (transfer(op.pc & -icache.line_bytes, icache.line_bytes, "read"),))
        if stage == 2:
            if op.kind in {"mult", "dmult", "div", "ddiv"}:
                # SCO-145 C03: table durations include the normal issue cycle.
                # Global extra hold is duration-1, not duration+base issue.
                return getattr(parameters, op.kind + "_cycles").point
            if op.kind == "eret":
                return 1 + parameters.eret_stall.point
            if op.kind == "fpu":
                return op.ex_cycles
        if stage == 3:
            if op.kind in {"cache_wb", "cache_inv"}:
                if op.kind == "cache_wb":
                    n = dcache.writeback(op.address, op.size)
                    count["cache_writebacks"] += n
                    if n:
                        return 1 + parameters.cache_op.point + reserve(
                            cycle, n * parameters.writeback.point, "cache-writeback", f,
                            (transfer(op.address & -dcache.line_bytes, dcache.line_bytes, "write"),))
                    return 1 + parameters.cache_op.point
                count["cache_invalidations"] += dcache.invalidate(op.address, op.size)[0]
                return 1 + parameters.cache_op.point
            if op.kind in {"load", "store"}:
                uncached = not op.cached or 0xA0000000 <= op.address <= 0xBFFFFFFF
                if uncached:
                    direction = "read" if op.kind == "load" else "write"
                    return 1 + reserve(cycle, parameters.uncached.point, "uncached", f,
                                       (transfer(op.address, op.size, direction),))
                result = dcache.access(op.address, op.kind == "store")
                count["d_fills"] += result.line_fills
                count["dirty_evictions"] += result.dirty_evictions
                line(f, "D-" + op.kind, op.address, dcache.line_bytes, result.hit)
                if result.hit:
                    return 1
                transfers = []
                if result.dirty_victim_address is not None:
                    transfers.append(transfer(result.dirty_victim_address, dcache.line_bytes, "write"))
                transfers.append(transfer(op.address & -dcache.line_bytes, dcache.line_bytes, "read"))
                duration = parameters.d_fill.point + result.dirty_evictions * parameters.writeback.point
                return 1 + reserve(cycle, duration, "D-fill/writeback", f, tuple(transfers))
        return 1

    while issued < len(trace) or any(x is not None for x in slots):
        if cycle >= max_cycles:
            raise ValueError("CPU cycle limit exceeded")
        if slots[0] is None and issued < len(trace):
            slots[0] = _Flight(issued)
            issued += 1
        occupancy.append(tuple(None if f is None else f.index for f in slots))
        # Initiate older memory requests first. Younger stages cannot start
        # service while a DC miss or global multi-cycle interlock holds them.
        for stage in (4, 3, 2, 1, 0):
            f = slots[stage]
            if f is None:
                continue
            if stage < 3 and slots[3] is not None and slots[3].remaining.get(3, 1) > 1:
                continue
            if stage != 2 and slots[2] is not None and slots[2].remaining.get(2, 1) > 1:
                continue
            if stage not in f.remaining:
                f.remaining[stage] = latency(stage, f)
        dc_hold = slots[3] is not None and slots[3].remaining.get(3, 1) > 1
        ex_hold = not dc_hold and slots[2] is not None and slots[2].remaining.get(2, 1) > 1
        if ex_hold:
            count["multicycle"] += 1
            slots[2].remaining[2] -= 1
            cycle += 1
            continue
        for stage in (4, 3, 2, 1, 0):
            f = slots[stage]
            if f is None or (dc_hold and stage < 3):
                continue
            remaining = f.remaining.get(stage, 1)
            if remaining > 1:
                f.remaining[stage] -= 1
                continue
            op = trace[f.index]
            if stage == 1:
                blocked = {r for r in op.reads if r != "zero" and ready.get(r, 0) > cycle+1}
                if blocked:
                    count["fpu_use" if blocked & fpu_writers else "load_use"] += 1
                    continue
            if stage == 4:
                slots[stage] = None
                retired += 1
            elif slots[stage+1] is None:
                if stage == 1:
                    for reg in op.writes:
                        if reg != "zero":
                            ready[reg] = inf
                            fpu_writers.discard(reg)
                            if op.kind == "fpu":
                                fpu_writers.add(reg)
                if stage == 2 and op.kind != "load" or stage == 3 and op.kind == "load":
                    for reg in op.writes:
                        if reg != "zero":
                            # NEC §7.6/table 7-14: COP1 ALU has no EX-to-RF bypass.
                            ready[reg] = cycle + 1 + (op.kind == "fpu")
                slots[stage+1], slots[stage] = f, None
        cycle += 1
    return CPUResult(cycle, retired, tuple(occupancy), count, tuple(service),
                     cache_lines=tuple(cache_lines))
