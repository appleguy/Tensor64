"""CP-SAT issue-cycle model for RSP inner loops.

A kernel template emits a logical instruction list with physical registers
assigned (rotating pools), exactly as a hand writer lays out the code.
Dependencies are then derived from the physical registers in logical order
(RAW with the rsp_pipe latency of the producing op, WAR/WAW latency 1), the
SU and VU units get one issue slot per cycle each (dual issue), load->store
spacing follows rsp_pipe, and CP-SAT minimises the makespan exactly.

Schedule model: Malik & van Beek, "Optimal Basic Block Instruction
Scheduling for Multiple-Issue Processors using Constraint Programming"
(ICTAI 2006): one issue-cycle variable per op, latency constraints
issue(j) >= issue(i) + l(i,j), and a per-unit resource constraint. Here the
resource constraint is AllDifferent on issue cycles within each unit.

Timing rules are not defined here: latencies, pairing and hazards come from
codesign/event_sim/rsp_pipe.py (see GENERATE.md step 1). The emitted listing
is checked with rsp_pipe.simulate and, for the q8 loop, with the Ares
console-3b event runner behind codesign/kernels/costs.json.
"""
from __future__ import annotations

from dataclasses import dataclass

from ortools.sat.python import cp_model

# Latencies from codesign/event_sim/rsp_pipe.py:187-192.
LAT_VEC = 4        # vector-register result ready
LAT_SU_LOAD = 3    # scalar load result ready
LAT_SU_ALU = 1     # scalar ALU result ready
LAT_ACC = 1        # unverified forwarding assumption (rsp_pipe.py:188-189); parameterised


def vec_reg(n: int) -> str:
    return f"$V{n:02d}"


@dataclass
class Op:
    asm: str                      # emitted instruction text (physical regs)
    unit: str                     # "SU" or "VU"
    reads: frozenset[str]         # physical registers read ($Vxx, S:t0, ACC)
    writes: frozenset[str]
    load: bool = False
    store: bool = False
    latency_of_result: int = 1    # cycles until a reader of writes[] may issue
    tag: str = ""


def _edges(ops: list[Op], lat_acc: int):
    """(before, after, latency) triples from physical-register use in logical order."""
    edges = []
    last_writer: dict[str, int] = {}
    readers_since_write: dict[str, list[int]] = {}
    for j, op in enumerate(ops):
        for reg in sorted(op.reads):
            if reg in last_writer:
                w = last_writer[reg]
                src = ops[w]
                if reg == "ACC":
                    lat = lat_acc
                elif reg.startswith("$V"):
                    lat = LAT_VEC
                elif src.load:
                    lat = LAT_SU_LOAD
                else:
                    lat = LAT_SU_ALU
                edges.append((w, j, lat))
            readers_since_write.setdefault(reg, []).append(j)
        for reg in sorted(op.writes):
            for r in readers_since_write.get(reg, []):
                if r != j:
                    edges.append((r, j, 1))          # WAR: writer strictly later
            if reg in last_writer and last_writer[reg] != j:
                edges.append((last_writer[reg], j, 1))  # WAW
            last_writer[reg] = j
            readers_since_write[reg] = []
    return edges


def greedy_schedule(ops: list[Op], lat_acc: int = LAT_ACC, extra_edges=()) -> list[int]:
    """List-schedule hint: earliest cycle respecting edges and one op per unit per cycle."""
    edges = _edges(ops, lat_acc) + list(extra_edges)
    succ: list[list[tuple[int, int]]] = [[] for _ in ops]
    for a, b, lat in edges:
        succ[a].append((b, lat))
    ready = [0] * len(ops)
    indeg = [0] * len(ops)
    for a, b, _ in edges:
        indeg[b] += 1
    starts = [-1] * len(ops)
    used: dict[str, set[int]] = {"SU": set(), "VU": set()}
    frontier = [i for i in range(len(ops)) if indeg[i] == 0]
    while frontier:
        i = frontier.pop(0)
        c = ready[i]
        while c in used[ops[i].unit]:
            c += 1
        starts[i] = c
        used[ops[i].unit].add(c)
        for b, lat in succ[i]:
            ready[b] = max(ready[b], c + lat)
            indeg[b] -= 1
            if indeg[b] == 0:
                frontier.append(b)
    return starts


def schedule(ops: list[Op], *, lat_acc: int = LAT_ACC, time_limit_s: float = 120.0,
             horizon: int | None = None, extra=None, extra_edges=(), load_store=True,
             hint=None, seed: int = 0):
    """Exact minimum-makespan issue cycle per op. Returns (starts, info)."""
    n = len(ops)
    if horizon is None:
        horizon = 4 * n + 64
    model = cp_model.CpModel()
    start = [model.new_int_var(0, horizon, f"s{i}") for i in range(n)]
    for unit in ("SU", "VU"):
        idx = [i for i, o in enumerate(ops) if o.unit == unit]
        model.add_all_different([start[i] for i in idx])
    for a, b, lat in _edges(ops, lat_acc):
        model.add(start[b] >= start[a] + lat)
    for a, b, lat in extra_edges:
        model.add(start[b] >= start[a] + lat)
    if load_store:
        loads = [i for i, o in enumerate(ops) if o.load]
        stores = [i for i, o in enumerate(ops) if o.store]
        for s in stores:  # rsp_pipe.py:236-237 load_store_2
            for l in loads:
                model.add(start[s] - start[l] != 2)
    if hint is not None:
        for i, v in enumerate(hint):
            model.add_hint(start[i], v)
    if extra is not None:
        extra(model, start, ops)
    makespan = model.new_int_var(0, horizon + 1, "makespan")
    for i in range(n):
        model.add(makespan >= start[i] + 1)
    model.minimize(makespan)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_workers = 8
    solver.parameters.random_seed = seed
    status = solver.solve(model)
    info = {
        "status": solver.status_name(status),
        "optimal": status == cp_model.OPTIMAL,
        "proven_optimal": status == cp_model.OPTIMAL,
        "makespan": solver.value(makespan) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
        "bound": solver.best_objective_bound if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
        "ops": n,
        "su": sum(1 for o in ops if o.unit == "SU"),
        "vu": sum(1 for o in ops if o.unit == "VU"),
        "lower_bound": lower_bound(ops, lat_acc),
    }
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no schedule: {solver.status_name(status)}")
    return [solver.value(s) for s in start], info


def lower_bound(ops: list[Op], lat_acc: int = LAT_ACC) -> int:
    """Max of per-unit op counts, ACC chain length, and DAG critical path."""
    lb = max(sum(1 for o in ops if o.unit == u) for u in ("SU", "VU"))
    dist = [0] * len(ops)
    for a, b, lat in _edges(ops, lat_acc):
        dist[b] = max(dist[b], dist[a] + lat)
    lb = max(lb, max(dist[a] + 1 for a in range(len(ops))))
    acc = sum(1 for o in ops if "ACC" in o.reads or "ACC" in o.writes)
    lb = max(lb, acc * lat_acc if lat_acc else 0)
    return lb


def emit(ops: list[Op], starts: list[int]) -> list[str]:
    order = sorted(range(len(ops)), key=lambda i: (starts[i], 0 if ops[i].unit == "SU" else 1, i))
    return [ops[i].asm for i in order]


def peak_live_vector_regs(ops: list[Op], starts: list[int]) -> int:
    """Max simultaneously-live SSA vector values (def cycle .. last use cycle)."""
    def_cycle: dict[str, int] = {}
    last_use: dict[str, int] = {}
    for i, op in enumerate(ops):
        for r in op.writes:
            if r.startswith("$V"):
                def_cycle[r] = starts[i]
        for r in op.reads:
            if r.startswith("$V"):
                last_use[r] = starts[i]
    # Physical regs are reused; count distinct live values per def/use pair instead:
    events = []
    seen: dict[str, int] = {}
    for i, op in enumerate(ops):
        for r in op.writes:
            if r.startswith("$V"):
                seen[r] = starts[i]
        for r in op.reads:
            if r.startswith("$V") and r in seen:
                events.append((seen.pop(r), starts[i]))
    if not events:
        return 0
    peak = 0
    for c in range(min(a for a, _ in events), max(b for _, b in events) + 1):
        peak = max(peak, sum(1 for a, b in events if a <= c <= b))
    return peak
