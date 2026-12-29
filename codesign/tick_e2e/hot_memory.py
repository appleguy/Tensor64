"""Additional cached data contacts, never extra wall time or DMA permissions."""
from dataclasses import replace

from .joint_precision import Access


class UnknownAccess(ValueError):
    """The requested sensitivity cannot be ranked with this binding."""


def resolved(accesses, duration):
    """None denotes missing evidence. An explicit empty sequence means no touches."""
    if accesses is None:
        raise UnknownAccess("missing CPU access stream")
    for a in accesses:
        if (a is None or a.op not in ("R", "W") or
                any(type(x) is not int for x in (a.address, a.size, a.begin, a.end))):
            raise UnknownAccess("unresolved cached CPU access")
        if not (0 <= a.begin < a.end <= duration and a.size > 0 and
                0x80000000 <= a.address < a.address + a.size <= 0x80800000):
            raise ValueError("CPU access outside window or cached RDRAM")
        yield a


def pipeline_accesses(trace, start=0):
    """One Count marker per data lookup, including hits. Never replay fills twice.

    The caller binds a disjoint CPUTrace window to the candidate. Lookup times
    reflect the supplied pipeline scenario, not a refit after placement.
    """
    from codesign.pipeline.cpu import simulate_cpu

    for op in trace.instructions:
        if op.kind in ("cache_inv", "cache_wb"):
            raise UnknownAccess("bind cache maintenance separately")
        if op.kind in ("load", "store") and (not op.cached or op.address is None or
                                              not 0x80000000 <= op.address < 0x80800000):
            raise UnknownAccess(f"unbound cached address at {op.pc:#x}")
    result = simulate_cpu(trace.instructions, trace.parameters, warm_i=trace.warm_i,
                          warm_d=trace.warm_d, trace_memory=True)
    for line in result.cache_lines:
        if line["owner"] != "I":
            op = trace.instructions[line["index"]]
            tick = start + line["cycle"] // 2
            yield Access(tick, tick + 1, "W" if op.kind == "store" else "R", op.address, op.size)


def bind_fence(fence, accesses):
    """Replace a coarse closed-guest trace in full, retaining its time and holds."""
    return replace(fence, trace=tuple(resolved(accesses, fence.duration)))
