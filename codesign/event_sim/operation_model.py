"""Integer-clock discrete events with directional RDRAM service slowdown.

Each operation has one execution engine and optionally one RDRAM traffic
class. An engine is unary. A piecewise constant traffic matrix prices shared
memory only while the traffic classes actually overlap. Time is integer;
service between events is rational and never rounded per overlap segment.
Unknown matrix entries are the explicit no-interaction hypothesis. U08 is a
pairwise mechanism check, not model-wide validation or a bandwidth oracle.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import ceil

from .resource_dag import ScheduleError, Task, _validate

MEMORY = frozenset(("cpu_cached", "cpu_uncached", "sp_dma", "pi"))
U08 = {
    ("sp_dma", "pi"): Fraction("1.0427"),
    ("pi", "sp_dma"): Fraction("1.0001"),
    ("cpu_cached", "pi"): Fraction("1.00004"),
    ("pi", "cpu_cached"): Fraction("1.00244"),
}
UNCOUPLED = Fraction(1)
# U08 showed little observable overlap for the uncached streaming kernel.
# Use it as a conservative exclusivity policy for *tagged* uncached service,
# not for cached instruction execution or a generic CPU instruction.
EXCLUSIVE = frozenset(("sp_dma", "cpu_uncached"))


@dataclass(frozen=True)
class Op:
    name: str
    ticks: int
    engine: str
    deps: tuple[str, ...] = ()
    memory: str | None = None
    ready: int = 0


@dataclass(frozen=True)
class Span:
    start: int
    end: int


@dataclass(frozen=True)
class Schedule:
    end: int
    spans: dict[str, Span]
    busy: dict[str, int]
    # Shared RDRAM union occupancy and time by simultaneous class set.
    memory_busy: int
    memory_overlap: dict[tuple[str, ...], int]


def simulate(ops, slowdown=None):
    """Issue eligible operations in input order. Complete before issuing ties."""
    ops = tuple(ops)
    engines = {op.engine: 1 for op in ops if op.engine != "fence"}
    tasks = [Task(op.name, op.ticks, (op.engine,) if op.engine != "fence" else (),
                  op.deps, op.ready) for op in ops]
    _validate(tasks, engines)
    for op in ops:
        if op.memory is not None and op.memory not in MEMORY:
            raise ScheduleError(f"invalid memory class: {op.memory}")
        if op.engine == "fence" and (op.ticks or op.memory is not None):
            raise ScheduleError("a fence must be zero service without memory traffic")
    matrix = {}
    for pair, rate in (U08 if slowdown is None else slowdown).items():
        if not isinstance(pair, tuple) or len(pair) != 2 or set(pair) - MEMORY:
            raise ScheduleError(f"invalid memory pair: {pair}")
        if isinstance(rate, bool):
            raise ScheduleError(f"non-rational duration multiplier: {rate}")
        try:
            ratio = rate if isinstance(rate, Fraction) else Fraction(str(rate))
        except (ValueError, ZeroDivisionError) as exc:
            raise ScheduleError(f"non-rational duration multiplier: {rate}") from exc
        if ratio < 1:
            raise ScheduleError(f"duration slowdown must be >= 1: {pair}")
        matrix[pair] = ratio

    order = {op.name: i for i, op in enumerate(ops)}
    children, needed = defaultdict(list), [len(op.deps) for op in ops]
    for i, op in enumerate(ops):
        for dep in op.deps:
            children[order[dep]].append(i)
    future, eligible = [], []
    for i, op in enumerate(ops):
        if not needed[i]:
            heappush(future, (op.ready, i))

    now = 0
    spans, busy, memory = {}, Counter(), Counter()
    active = {}   # engine -> (operation index, issue, remaining nominal work)

    def complete(i, issue):
        op = ops[i]
        spans[op.name] = Span(issue, now)
        if op.engine != "fence":
            busy[op.engine] += now - issue
        for j in children[i]:
            needed[j] -= 1
            if needed[j] == 0:
                if ops[j].ready <= now:
                    heappush(eligible, j)
                else:
                    heappush(future, (ops[j].ready, j))

    while len(spans) < len(ops):
        while future and future[0][0] <= now:
            heappush(eligible, heappop(future)[1])
        blocked = []
        active_mem = {ops[i].memory for i, _, _ in active.values()}
        while eligible:
            i = heappop(eligible)
            op = ops[i]
            if op.engine in active or (
                op.memory in EXCLUSIVE and EXCLUSIVE <= active_mem | {op.memory}
            ):
                blocked.append(i)
                continue
            if op.ticks:
                active[op.engine] = (i, now, Fraction(op.ticks))
                active_mem.add(op.memory)
            else:
                complete(i, now)
        for i in blocked:
            heappush(eligible, i)
        if len(spans) == len(ops):
            break
        mems = tuple(sorted(ops[i].memory for i, _, _ in active.values()
                           if ops[i].memory is not None))
        rates, stops = {}, []
        if future:
            stops.append(future[0][0])
        for unit, (i, issue, remaining) in active.items():
            member = ops[i].memory
            factor = UNCOUPLED
            for other_unit, (j, _, _) in active.items():
                if unit != other_unit:
                    factor *= matrix.get((member, ops[j].memory), UNCOUPLED)
            rates[unit] = factor
            stops.append(now + ceil(remaining * factor))
        if not stops:
            raise ScheduleError("no advancing event")
        delta = min(stops) - now
        now += delta
        if mems:
            memory[mems] += delta
        for unit, (i, issue, remaining) in tuple(active.items()):
            remaining -= delta / rates[unit]
            if remaining > 0:
                active[unit] = (i, issue, remaining)
            else:
                del active[unit]
                complete(i, issue)
    return Schedule(now, spans, dict(busy), sum(memory.values()), dict(memory))
