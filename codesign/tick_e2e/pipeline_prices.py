"""Instruction-derived prices for explicitly bound Tick compute events."""

from dataclasses import dataclass, replace
from typing import Mapping

from codesign.pipeline.cpu import CPUInstruction, simulate_cpu
from codesign.pipeline.parameters import CPUParameters, RSPParameters
from codesign.pipeline.rsp import RSPInstruction, simulate_rsp

from .inventory import Quantity
from .workload import ModelWorkload


@dataclass(frozen=True)
class CPUTrace:
    source: str
    instructions: tuple[CPUInstruction, ...]
    parameters: CPUParameters = CPUParameters()
    warm_i: tuple[int, ...] = ()
    warm_d: tuple[int, ...] = ()

    def estimate(self):
        result = simulate_cpu(self.instructions, self.parameters, warm_i=self.warm_i, warm_d=self.warm_d)
        return result.cycles, {"retired": result.retired, "counters": result.counters}


@dataclass(frozen=True)
class RSPTrace:
    source: str
    instructions: tuple[RSPInstruction, ...]
    parameters: RSPParameters = RSPParameters()
    pairing: str = "conservative_v1"
    busy_windows: tuple[tuple[int, int, str], ...] = ()

    def estimate(self):
        result = simulate_rsp(self.instructions, self.parameters, pairing=self.pairing,
                              busy_windows=self.busy_windows)
        return result.cycles, {
            "instructions": result.instructions,
            "pairing": self.pairing,
            "dual_issues": result.dual_issues,
            "stalls": result.stalls,
            "uncertain_hazards": len(result.hazards),
        }


def bind_pipeline(workload: ModelWorkload, traces: Mapping[str, CPUTrace | RSPTrace]) -> ModelWorkload:
    """Reprice whole exclusive compute events before replay or solve.

    Each trace covers exactly one event's service window. Runtime code and
    linked address identities are supplied by the architecture adapter.
    The nominal Count ratios are CPU 1/2 and RSP 3/4. Per-event ceiling
    avoids understating a positive service on Tick's integer time grid.
    """
    events = {event.id: event for event in workload.graph.events}
    prices = dict(workload.event_prices)
    bindings = dict(workload.bindings)
    for event_id, trace in traces.items():
        event = events.get(event_id)
        if isinstance(trace, CPUTrace):
            engine, numerator, denominator = "cpu", 1, 2
        elif isinstance(trace, RSPTrace):
            engine, numerator, denominator = "rsp", 3, 4
        else:
            raise TypeError(f"{event_id}: expected CPUTrace or RSPTrace")
        if (event is None or event.kind != "op" or event.resources != (engine,) or
                event.service_ref is None or event.conversion or event.handoff or
                event.interruptible_at):
            raise ValueError(f"{event_id}: expected a priced, exclusive {engine} compute event")
        if not trace.instructions or not trace.source.strip():
            raise ValueError(f"{event_id}: missing instruction stream identity or contents")
        old_binding = bindings.get(event_id, {})
        if "pipeline" in old_binding:
            raise ValueError(f"{event_id}: pipeline already bound")
        cycles, counters = trace.estimate()
        ticks = (cycles * numerator + denominator - 1) // denominator
        prices[event_id] = Quantity(ticks, "cp0_tick", "SIM-PIPELINE", trace.source,
                                    calibration_domain=f"{engine}-instruction-stream",
                                    uncertainty="instruction model; not a physical service measurement")
        bindings[event_id] = {**old_binding, "pipeline": {
            "engine": engine,
            "cycles": cycles,
            **counters,
        }}
    return replace(workload, event_prices=prices, bindings=bindings)
