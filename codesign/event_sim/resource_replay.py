"""Resource-constrained, trace-anchored SimPy replay for acceptance 2.

This uses all observed issue times and operation durations, and is strictly a
conformance test of resource and interrupt semantics. It cannot predict
schedule changes because future issue times are NOT derived from a policy.
"""
from dataclasses import dataclass

from .engine import Machine, ModelError, Span
from .trace import TraceGraph, TraceError


@dataclass(frozen=True)
class ResourceReplay:
    main_wall_ticks: int
    modeled_main_wall_ticks: int
    matched_intervals: int
    pi_sd_nonoverlap: bool
    span_count: int
    resource_spans: list[Span]


def replay_resources(graph: TraceGraph) -> ResourceReplay:
    """Schedule physical PI/SD/RSP operations and ISR interrupts on SimPy.

    The CPU timeline's uninstrumented gaps are explicitly labeled
    'CPU occupancy/unattributed', NOT useful computation or idle time.
    """
    if not graph.records:
        raise TraceError("empty trace")
    first = graph.records[0].tick
    main_events = [rec for rec in graph.records if rec.source == "main"]
    isrs = [op for op in graph.operations if op.kind == "isr"]
    if len(main_events) < 2 or not isrs:
        raise TraceError("resource replay requires complete main and ISR streams")
    start, end = main_events[0].tick, main_events[-1].tick
    m = Machine()
    cpu_deltas = []
    for a, b in zip(main_events, main_events[1:]):
        ticks = b.tick - a.tick
        irq_ticks = sum(max(0, min(b.tick, op.end) - max(a.tick, op.start))
                        for op in isrs)
        if irq_ticks > ticks:
            raise TraceError("ISR overlaps or exceeds main time segment")
        cpu_deltas.append((f"cpu_occ_unattributed:{a.kind}", ticks - irq_ticks))
    m.start_cpu(cpu_deltas)
    for op in isrs:
        m.interrupt_cpu(str(op.arg), op.start - first, op.duration)
    original = []
    for op in graph.operations:
        if op.kind == "pi":
            m.schedule_pi(str(op.arg), op.start-first, op.duration)
            original.append(op)
        elif op.kind == "sd":
            m.schedule_sd(str(op.arg), op.start-first, op.duration)
            original.append(op)
        elif op.kind == "rsp_submit_wait_bound":
            m.schedule_rsp(str(op.arg), op.start-first, op.duration)
            original.append(op)
    m.run()
    expected = sorted((op.kind if op.kind != "rsp_submit_wait_bound" else "rsp",
                       op.start-first, op.end-first)
                      for op in original)
    simulated = sorted((s.resource, s.start, s.end)
                       for s in m.spans if s.resource in {"pi", "sd", "rsp"})
    if len(expected) != len(simulated) or expected != simulated:
        for wanted, actual in zip(expected, simulated):
            if wanted != actual:
                raise TraceError(f"trace replay resource mismatch: {wanted} vs {actual}")
        raise TraceError("trace replay resource count mismatch")
    # The main thread is single-writer and may not execute inside ISR.
    # Enforce aggregate wall, not guessed CPU hardware busy cycles.
    wall = end - start
    if m.main_done != wall:
        raise TraceError(f"CPU/ISR timeline mismatch: observed {wall}, SIM {m.main_done}")
    return ResourceReplay(wall, m.main_done, len(original), True,
                          len(m.spans), m.spans)
