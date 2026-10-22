"""Integer-CP0 SimPy execution model, independent of any specific policy.

Order at equal ticks: COMPLETE(0), ISR(1), CPU(2), ISSUE(3).
For a given priority, SimPy insertion sequence is the final tiebreaker.
Changing this rule must change the exact-tick regression tests.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import simpy
from simpy.events import Event

from .trace import TraceGraph, TraceError, TICKS_HZ

if simpy.__version__ != "4.1.2":
    raise ImportError(f"Tensor64 event_sim requires SimPy 4.1.2; loaded {simpy.__version__}")

COMPLETE, ISR, CPU, ISSUE = range(4)


class ModelError(ValueError):
    pass


class OrderedTick(Event):
    """Deterministic, explicitly prioritized integer tick timeout."""
    def __init__(self, env: simpy.Environment, delay: int, priority: int = CPU):
        if type(delay) is not int or delay < 0:
            raise ModelError("all time advances must be nonnegative integer CP0 ticks")
        if priority not in (COMPLETE, ISR, CPU, ISSUE):
            raise ModelError("invalid tie priority")
        super().__init__(env)
        self._ok = True
        self._value = None
        env.schedule(self, priority=priority, delay=delay)


@dataclass(frozen=True)
class Span:
    resource: str
    name: str
    start: int
    end: int
    wait: int = 0


class Machine:
    """Resources: CPU main + preemptive ISR, one RSP FIFO, one shared cart bus.

    SD and weight PI never overlap on the cart. Weight PI has a separate
    in-flight admission invariant: requests aren't silently queued.
    """
    def __init__(self):
        self.env = simpy.Environment()
        self.rsp = simpy.Resource(self.env, capacity=1)
        self.cart = simpy.Resource(self.env, capacity=1)
        self.spans: list[Span] = []
        self.events: list[tuple[int, str]] = []
        self._pi_inflight = False
        self._pi_submitted = False
        self._slot: dict[int, tuple[int, str]] = {}
        self._main = None
        self.main_done: int | None = None
        self.waits: dict[str, int] = defaultdict(int)

    def log(self, value: str) -> None:
        self.events.append((self.env.now, value))

    def run(self) -> None:
        self.env.run()
        if self._pi_inflight or self._pi_submitted:
            raise ModelError("simulator stopped with PI DMA still in flight")

    def schedule_rsp(self, name: str, at: int, duration: int):
        return self.env.process(self._rsp(name, at, duration))

    def _rsp(self, name, at, duration):
        yield OrderedTick(self.env, at, ISSUE)
        arrival = self.env.now
        with self.rsp.request() as req:
            yield req
            start = self.env.now
            self.waits["rsp"] += start - arrival
            self.log(f"rsp:{name}:start")
            yield OrderedTick(self.env, duration, COMPLETE)
            self.spans.append(Span("rsp", name, start, self.env.now,
                                   start - arrival))
            self.log(f"rsp:{name}:end")

    def schedule_pi(self, name: str, at: int, duration: int):
        return self.env.process(self._pi(name, at, duration))

    def _pi(self, name, at, duration):
        yield OrderedTick(self.env, at, ISSUE)
        if self._pi_submitted:
            raise ModelError("second weight PI submitted before prior PI completed")
        self._pi_submitted = True
        arrival = self.env.now
        with self.cart.request() as req:
            yield req
            start = self.env.now
            self._pi_inflight = True
            self.waits["pi_cart"] += start - arrival
            self.log(f"pi:{name}:start")
            yield OrderedTick(self.env, duration, COMPLETE)
            self.spans.append(Span("pi", name, start, self.env.now,
                                   start - arrival))
            self._pi_inflight = False
            self._pi_submitted = False
            self.log(f"pi:{name}:end")

    def schedule_sd(self, name: str, at: int, duration: int):
        return self.env.process(self._sd(name, at, duration))

    def _sd(self, name, at, duration):
        yield OrderedTick(self.env, at, ISSUE)
        arrival = self.env.now
        with self.cart.request() as req:
            yield req
            start = self.env.now
            self.waits["sd_cart"] += start - arrival
            self.log(f"sd:{name}:start")
            yield OrderedTick(self.env, duration, COMPLETE)
            self.spans.append(Span("sd", name, start, self.env.now,
                                   start - arrival))
            self.log(f"sd:{name}:end")

    def start_cpu(self, intervals: list[tuple[str, int]]):
        if self._main is not None:
            raise ModelError("CPU main already started")
        self._main = self.env.process(self._cpu_main(intervals))
        return self._main

    def _cpu_main(self, intervals):
        for name, duration in intervals:
            if type(duration) is not int or duration < 0:
                raise ModelError("CPU duration must be an integer CP0 tick count")
            remaining = duration
            while remaining:
                begin = self.env.now
                try:
                    yield OrderedTick(self.env, remaining, CPU)
                    self.spans.append(Span("cpu", name, begin, self.env.now))
                    remaining = 0
                except simpy.Interrupt as exc:
                    elapsed = self.env.now - begin
                    self.spans.append(Span("cpu", name, begin, self.env.now))
                    remaining -= elapsed
                    if not isinstance(exc.cause, tuple) or len(exc.cause) != 2:
                        raise ModelError("ISR interrupt must carry (name,duration)")
                    irq_name, irq_duration = exc.cause
                    irq_begin = self.env.now
                    self.log(f"isr:{irq_name}:enter")
                    yield OrderedTick(self.env, irq_duration, COMPLETE)
                    self.spans.append(Span("isr", irq_name, irq_begin, self.env.now))
                    self.log(f"isr:{irq_name}:exit")
        self.main_done = self.env.now

    def interrupt_cpu(self, name: str, at: int, duration: int):
        return self.env.process(self._interrupt(name, at, duration))

    def _interrupt(self, name, at, duration):
        yield OrderedTick(self.env, at, ISR)
        if self._main is None or not self._main.is_alive:
            raise ModelError("ISR requires running CPU process")
        self._main.interrupt((name, duration))

    def slot_transition(self, load: int, state: str) -> None:
        """Three slots by load % 3. Explicit consume before any reuse."""
        if type(load) is not int or load < 0:
            raise ModelError("invalid load ID")
        slot = load % 3
        prev = self._slot.get(slot)
        if state == "LOADING":
            if prev is not None:
                raise ModelError(f"ring slot {slot} not free for load {load}")
        elif state == "LOADED":
            if prev != (load, "LOADING"):
                raise ModelError("LOADED requires same load in LOADING")
        elif state == "READY":
            if prev != (load, "LOADED"):
                raise ModelError("READY requires same load in LOADED")
        else:
            raise ModelError(f"invalid slot state {state}")
        self._slot[slot] = (load, state)
        self.log(f"slot:{slot}:{load}:{state}")

    def consume_slot(self, load: int) -> None:
        slot = load % 3
        if self._slot.get(slot) != (load, "READY"):
            raise ModelError("consume requires ready matching slot")
        del self._slot[slot]


@dataclass
class ReplayResult:
    source: str
    token_walls: dict[int, int]
    steady_ticks: float
    duration_ticks: int
    resource_busy_ticks: dict[str, int]
    waits_ticks: dict[str, int]
    invariant_ok: bool
    replay_mode: str = "trace-anchored-self-consistency"
    # This is deliberately NOT a policy prediction.


def _union_length(spans: list[tuple[int, int]]) -> int:
    total = 0
    last_end = None
    for start, end in sorted(spans):
        if last_end is None or start >= last_end:
            total += end - start
            last_end = end
        elif end > last_end:
            total += end - last_end
            last_end = end
    return total


def replay_recorded(graph: TraceGraph) -> ReplayResult:
    """Replay each recorded timestamp gap with SimPy.

    This acceptance-2 self-test checks parser/graph/timebase integrity.
    It uses THIS trace's observed timings. It MUST NOT be used to claim any
    schedule effect; held-outs require a separate calibrated policy runner.
    """
    if not graph.records:
        raise TraceError("empty replay")
    env = simpy.Environment()
    state = {"token_start": {}, "walls": {}, "seen": []}
    first = graph.records[0].tick
    def play():
        prev = first
        for rec in graph.records:
            yield OrderedTick(env, rec.tick - prev, CPU)
            if rec.kind == "TOKEN_BEG":
                state["token_start"][rec.arg] = env.now
            elif rec.kind == "TOKEN_END":
                if rec.arg not in state["token_start"]:
                    raise TraceError("TOKEN_END without begin")
                state["walls"][rec.arg] = env.now - state["token_start"][rec.arg]
            state["seen"].append(rec.ordinal)
            prev = rec.tick
    env.process(play())
    env.run()
    if len(state["seen"]) != len(graph.records):
        raise TraceError("replay lost events")
    resource_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for op in graph.operations:
        if op.kind in ("pi", "sd", "isr", "rsp_wait", "cache", "fence", "cpu_stage"):
            resource_intervals[op.kind].append((op.start, op.end))
    busy = {kind: _union_length(intervals)
            for kind, intervals in resource_intervals.items()}
    waits = {k: busy.get(k, 0) for k in ("rsp_wait", "fence", "sd_pi_wait")}
    starts = [o.start for o in graph.token_ops]
    return ReplayResult(
        source=graph.source, token_walls=state["walls"],
        steady_ticks=((starts[2]-starts[1])+(starts[3]-starts[2]))/2
          if len(starts) >= 4 else float("nan"),
        duration_ticks=env.now, resource_busy_ticks=busy,
        waits_ticks=waits, invariant_ok=True,
    )
