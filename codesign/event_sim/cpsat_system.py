"""SIM only. Coarse CP-SAT screening with ordered passes and a fixed PI ring.

Model-1 supplies per-pass price alternatives, aggregate payload counts and
service times. Assume proportional contiguous groups of loads and consumers,
no cross-token prefetch and a mandatory PI-exclusive SD job when priced.
Caller prices IMEM, DMEM and CPU work inside each choice. The solver cannot
derive these from resource names, predict routing, validate an address map
or calibrate a throughput claim. A repetition average includes fill/drain.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .cpsat_schedule import BufferLease, ChoiceTask, ResourceChoice, solve_resource_choices


class ModelError(ValueError):
    pass


def _count(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ModelError(f"expected {name} >= {minimum} in integer units")


@dataclass
class ModelDescription:
    name: str
    loops: int
    passes: int
    loads_per_token: int
    load_bytes: int
    ring_slots: int
    kernels: list[dict]
    sd_ticks: int = 0
    isr_ticks: int = 0
    load_ticks: dict[str, int] = field(default_factory=dict)
    memory_kib: int = 0
    fixed_bytes: int = 0

    def validate(self):
        for key in ("loops", "passes", "loads_per_token", "load_bytes", "ring_slots"):
            _count(key, getattr(self, key))
        for key in ("fixed_bytes", "memory_kib", "sd_ticks", "isr_ticks"):
            _count(key, getattr(self, key), minimum=0)
        if not self.name or not self.kernels or not self.load_ticks:
            raise ModelError("missing model name, kernel or PI prices")
        for regime, ticks in self.load_ticks.items():
            _count(regime, ticks)
        for k in self.kernels:
            _count("kernel ticks", k.get("ticks"))
            if not k.get("name") or not isinstance(k.get("resources"), list) or not k["resources"]:
                raise ModelError("kernel needs a name and resource list")
            _count("kernel DMEM", k.get("dmem_bytes", 0), minimum=0)
            if k.get("dmem_bytes", 0) > 4096:
                raise ModelError("kernel exceeds DMEM")
        return self

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_bytes())
        if d.get("schema") != "n64-opt-system/model-1":
            raise ModelError("unsupported model schema")
        try:
            return cls(**{k: d[k] for k in cls.__annotations__ if k in d}).validate()
        except (KeyError, TypeError, AttributeError) as exc:
            raise ModelError("missing or invalid model fields") from exc


def build_tasks_and_leases(m: ModelDescription, regime: str):
    m.validate()
    if regime not in m.load_ticks:
        raise ModelError(f"missing PI price for {regime}")
    tasks, leases = [], []
    # A tile must stay live through its LAST consumer. When one pass takes
    # multiple tiles it holds the whole group simultaneously.
    n, p = m.loads_per_token, m.passes
    consumers = [[] for _ in range(n)]
    inputs = [[] for _ in range(p)]
    for i in range(max(n, p)):
        load = i * n // max(n, p)
        consumer = i * p // max(n, p)
        consumers[load].append(consumer)
        inputs[consumer].append(load)
    if max(map(len, inputs)) > m.ring_slots:
        raise ModelError("a pass needs more simultaneous loads than the ring holds")
    compute = tuple(ResourceChoice(k["name"], k["ticks"], tuple(k["resources"])) for k in m.kernels)
    done = None
    for t in range(m.loops):
        loads = [f"t{t}_load{i}" for i in range(n)]
        passes = [f"t{t}_pass{i}" for i in range(p)]
        if m.sd_ticks:
            sd = f"t{t}_sd"
            tasks.append(ChoiceTask(sd, (ResourceChoice("read", m.sd_ticks, ("pi", "sd")),),
                                    (done,) if done else ()))
            done = sd
        if m.isr_ticks:
            isr = f"t{t}_isr"
            tasks.append(ChoiceTask(isr, (ResourceChoice("service", m.isr_ticks, ("cpu",)),),
                                    (done,) if done else ()))
            done = isr
        for j, name in enumerate(loads):
            deps = [loads[j - 1]] if j else ([done] if done else [])
            if j >= m.ring_slots:
                deps.append(passes[consumers[j - m.ring_slots][-1]])
            pi = ResourceChoice(f"slot{j % m.ring_slots}", m.load_ticks[regime], ("pi",))
            tasks.append(ChoiceTask(name, (pi,), tuple(deps)))
            leases.append(BufferLease(name, passes[consumers[j][-1]], m.load_bytes))
        for j, name in enumerate(passes):
            deps = [loads[i] for i in inputs[j]]
            if j:
                deps.append(passes[j - 1])
            tasks.append(ChoiceTask(name, compute, tuple(deps)))
        done = passes[-1]
    return tasks, leases


def solve_description(m: ModelDescription, *, regime: str, memory_limit: int,
                      time_limit_s: float = 30.0, workers: int = 4, top: int = 1):
    """Budget, fixed residency and each buffer are in BYTES."""
    m.validate()
    _count("memory_limit", memory_limit, minimum=0)
    slots = min(m.ring_slots, m.loads_per_token, (memory_limit - m.fixed_bytes) // m.load_bytes)
    if slots * m.passes < m.loads_per_token:
        return []
    tasks, leases = build_tasks_and_leases(replace(m, ring_slots=slots), regime)
    result = solve_resource_choices(tasks, leases, memory_limit=memory_limit,
                                    fixed_bytes=m.fixed_bytes, top=top,
                                    time_limit_s=time_limit_s, workers=workers)
    for row in result:
        row.update(ring_slots=slots, reserved_bytes=m.fixed_bytes + slots * m.load_bytes)
    return result


def steady_period_ms(result: dict, loops: int) -> float:
    """Average across finite repetitions, including fill and drain."""
    _count("loops", loops)
    return result["makespan_ticks"] / loops / 46875.0


def frontier(m: ModelDescription, *, regime: str, memory_steps: list[int],
             time_limit_s: float = 30.0, workers: int = 4) -> list[dict]:
    """Sweep KiB budgets. Empty solves can mean timeout or infeasibility."""
    rows = []
    for kib in memory_steps:
        _count("budget in KiB", kib)
        results = solve_description(m, regime=regime, memory_limit=kib * 1024,
                                    time_limit_s=time_limit_s, workers=workers)
        row = {"memory_kib": kib, "evidence": "SIM-UNVALIDATED"}
        if results:
            r = results[0]
            row.update(makespan_ticks=r["makespan_ticks"], reserved_bytes=r["reserved_bytes"],
                       ring_slots=r["ring_slots"], steady_period_ms=steady_period_ms(r, m.loops),
                       optimal=r["optimal"])
        else:
            row.update(no_solution=True)
        rows.append(row)
    return rows
