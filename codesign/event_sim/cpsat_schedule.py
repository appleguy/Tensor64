"""OR-Tools CP-SAT token-schedule model built from the same calibrated program Tick executes (label SIM-CPSAT).

Scope (v1): the non-SD baseline program (`p5_steady`, policy "none", no router/overlap extension). The CPU program order,
RSP FIFO, serial PI loads, fences and the 3-slot weight ring are Tick's own semantics (`resim.TokenSim`); nothing is refit.
Unsupported instruction kinds raise, so a program with SD/overlap never silently solves a different problem.

Model: one integer time per CPU sync event (token begin/end, RSP submit, RSP wait end, fence end, pass begin), RSP command
start/end (single FIFO engine), PI load issue/end (one DMA at a time, then `isr_ticks` before the next issue), and ring
eligibility `issue[k] >= release[k - ring_slots]`. Every constraint is a lower bound and the objective minimises the finish
time, so the solution is the as-soon-as-possible schedule. Because the program order is fixed, that schedule IS Tick's, which
`asap_longest_path` cross-checks without CP-SAT. The solver adds value when a knob changes the problem (ring depth, release
point), where it returns the optimum and the bound.

Known difference from Tick: Tick preempts the CPU for `isr_ticks` at every PI completion (cost only when the CPU is working);
this model charges no CPU time for ISRs and keeps the PI issue gap, so it is exact only when the CPU has slack (the PI-bound
baseline: period equal to the tick) and optimistic otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .calibration import Calibration
from .trace import TICKS_HZ

SUPPORTED = {"TOKEN_BEG", "TOKEN_END", "STAGE_BEG", "STAGE_END", "CACHE_BEG", "CACHE_END", "RSP_SUBMIT", "RSP_WAIT_BEG",
             "RSP_WAIT_END", "FENCE_BEG", "FENCE_END", "PASS_BEG", "PASS_END"}


class CpsatError(RuntimeError):
    pass


@dataclass
class Event:
    kind: str                   # token_beg | token_end | rsp_submit | rsp_wait | fence | pass_beg
    work: int                   # CPU ticks since the previous sync event (includes this instruction's delay)
    post: int = 0               # CPU ticks charged after this event (fence poll overhead)
    cmd: int | None = None      # rsp command index (submit/wait)
    load: int | None = None     # fence target load
    release: int | None = None  # load retired at this event
    token: int | None = None


@dataclass
class Dag:
    events: list[Event]
    rsp_ticks: list[int]                 # per RSP command, FIFO order = submission order
    load_ticks: dict[int, int]           # PI load id -> DMA ticks (first load carries the warm-up residual)
    first_load: int                      # lowest PI load issued in the window (in flight at token 0)
    last_load: int                       # exclusive
    preloaded: tuple[int, ...]
    isr_ticks: int
    ring_slots: int = 3
    token_begin: list[int] = field(default_factory=list)  # event indices
    token_end: list[int] = field(default_factory=list)


def extract(c: Calibration, groups: int = 5, loops: int = 2) -> Dag:
    if c.case != "p5_steady":
        raise CpsatError("v1 supports the non-SD p5_steady program only")
    bad = {i.kind for i in c.program} - SUPPORTED
    if bad:
        raise CpsatError(f"unsupported instruction kinds: {sorted(bad)}")
    loads = 2 * groups
    base = 124 * loads
    events: list[Event] = []
    rsp_ticks: list[int] = []
    latest: dict[int, int] = {}
    token = -1
    acc = 0
    token_begin: list[int] = []
    token_end: list[int] = []
    for ins in c.program:
        acc += ins.delay
        k, arg = ins.kind, ins.arg
        ev = None
        if k == "TOKEN_BEG":
            token = arg
            ev = Event("token_beg", acc, token=arg)
            token_begin.append(len(events))
        elif k == "TOKEN_END":
            ev = Event("token_end", acc, release=base + loads * token + loads - 1, token=token)
            token_end.append(len(events))
        elif k == "RSP_SUBMIT":
            if arg not in c.rsp_ticks:
                raise CpsatError(f"uncalibrated RSP command {arg}")
            latest[arg] = len(rsp_ticks)
            rsp_ticks.append(c.rsp_ticks[arg])
            ev = Event("rsp_submit", acc, cmd=latest[arg])
        elif k == "RSP_WAIT_END":
            if arg not in latest:
                raise CpsatError(f"RSP wait without submission: {arg}")
            ev = Event("rsp_wait", acc, cmd=latest[arg])
        elif k == "FENCE_END":
            ev = Event("fence", acc, post=c.fence_overhead, load=arg)
        elif k == "PASS_BEG":
            rel = None
            prev = arg - 1
            if arg and (prev // 2) % loops == loops - 1:
                rel = base + loads * token + (prev // (2 * loops)) * 2 + (prev % 2)
            ev = Event("pass_beg", acc, release=rel)
        if ev is not None:
            events.append(ev)
            acc = 0
    if len(token_begin) != 4 or len(token_end) != 4:
        raise CpsatError("expected four tokens")
    first, last = base + 2, base + 4 * loads
    load_ticks = {k: c.pi_ticks[k % loads] for k in range(first, last)}
    if not c.initial_pi_residual_ticks:
        raise CpsatError("missing warm-up PI residual")
    load_ticks[first] = c.initial_pi_residual_ticks
    return Dag(events, rsp_ticks, load_ticks, first, last, (base, base + 1), c.isr_ticks, 3, token_begin, token_end)


def _release_index(dag: Dag) -> dict[int, int]:
    rel = {}
    for i, e in enumerate(dag.events):
        if e.release is not None:
            rel[e.release] = i
    return rel


def _period(starts: list[int]) -> float:
    return (starts[3] - starts[1]) / 2


def asap_longest_path(dag: Dag, ring_slots: int | None = None) -> dict:
    """Independent as-soon-as-possible evaluation (no CP-SAT): walk the program once; a PI load is issued as soon as the
    previous load ended plus the ISR gap and the load that used its ring slot was retired."""
    S = ring_slots or dag.ring_slots
    rel_ev = _release_index(dag)
    loads = list(range(dag.first_load, dag.last_load))
    end: dict[int, int] = {}
    known: dict[int, int] = {}      # release event index -> time it ran
    cmd_end: list[int] = [0] * len(dag.rsp_ticks)
    t_ev = [0] * len(dag.events)

    def resolve() -> None:
        while len(end) < len(loads) and loads[len(end)] != dag.first_load:
            k = loads[len(end)]
            gate = end[k - 1] + dag.isr_ticks
            r = k - S
            if r in rel_ev:
                if rel_ev[r] not in known:
                    return
                gate = max(gate, known[rel_ev[r]])
            end[k] = gate + dag.load_ticks[k]

    t, post, prev_cmd_end = 0, 0, 0
    for i, e in enumerate(dag.events):
        t = t + post + e.work
        if e.kind == "rsp_wait":
            t = max(t, cmd_end[e.cmd])
        elif e.kind == "fence" and e.load >= dag.first_load:
            resolve()
            if e.load not in end:
                raise CpsatError(f"fence on load {e.load} waits for a ring release that has not happened yet")
            t = max(t, end[e.load])
        elif e.kind == "rsp_submit":
            cmd_end[e.cmd] = max(t, prev_cmd_end) + dag.rsp_ticks[e.cmd]
            prev_cmd_end = cmd_end[e.cmd]
        elif e.kind == "token_beg" and e.token == 0:
            end[dag.first_load] = t + dag.load_ticks[dag.first_load]
        t_ev[i], post = t, e.post
        if e.release is not None:
            known[i] = t
        resolve()
    starts = [t_ev[i] for i in dag.token_begin]
    return {"token_starts": starts, "period_ticks": _period(starts), "makespan_ticks": t_ev[dag.token_end[-1]]}


def solve(dag: Dag, *, ring_slots: int | None = None, time_limit_s: float = 60.0, workers: int = 8) -> dict:
    """CP-SAT: minimise the finish time of the last token. Returns schedule summary and solver status/bound."""
    from ortools.sat.python import cp_model
    S = ring_slots or dag.ring_slots
    m = cp_model.CpModel()
    horizon = sum(e.work + e.post for e in dag.events) + sum(dag.rsp_ticks) + sum(dag.load_ticks.values()) \
        + dag.isr_ticks * len(dag.load_ticks)
    T = [m.NewIntVar(0, horizon, f"t{i}") for i in range(len(dag.events))]
    cs = [m.NewIntVar(0, horizon, f"cs{c}") for c in range(len(dag.rsp_ticks))]
    ce = [m.NewIntVar(0, horizon, f"ce{c}") for c in range(len(dag.rsp_ticks))]
    issue = {k: m.NewIntVar(0, horizon, f"i{k}") for k in range(dag.first_load, dag.last_load)}
    end = {k: m.NewIntVar(0, horizon, f"e{k}") for k in range(dag.first_load, dag.last_load)}
    rel_ev = _release_index(dag)
    prev_post = 0
    for i, e in enumerate(dag.events):
        m.Add(T[i] >= (T[i - 1] + prev_post if i else 0) + e.work)
        prev_post = e.post
        if e.kind == "rsp_submit":
            m.Add(cs[e.cmd] >= T[i])
        elif e.kind == "rsp_wait":
            m.Add(T[i] >= ce[e.cmd])
        elif e.kind == "fence" and e.load >= dag.first_load:
            m.Add(T[i] >= end[e.load])
        elif e.kind == "token_beg" and e.token == 0:
            m.Add(issue[dag.first_load] >= T[i])
    for c in range(len(dag.rsp_ticks)):
        m.Add(ce[c] == cs[c] + dag.rsp_ticks[c])
        if c:
            m.Add(cs[c] >= ce[c - 1])
    for k in range(dag.first_load, dag.last_load):
        m.Add(end[k] == issue[k] + dag.load_ticks[k])
        if k > dag.first_load:
            m.Add(issue[k] >= end[k - 1] + dag.isr_ticks)
        r = k - S
        if r in rel_ev:
            m.Add(issue[k] >= T[rel_ev[r]])
    finish = T[dag.token_end[-1]]
    # Stage 1: optimal finish time and its bound. Stage 2: with the finish fixed, the earliest event times (ASAP schedule).
    m.Minimize(finish)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit_s
    s.parameters.num_workers = workers
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise CpsatError(f"CP-SAT status {s.StatusName(st)}")
    opt, bound, status, wall = s.Value(finish), s.BestObjectiveBound(), s.StatusName(st), s.WallTime()
    m.Add(finish == opt)
    m.Minimize(sum(T) + sum(issue.values()) + sum(cs))
    s2 = cp_model.CpSolver()
    s2.parameters.max_time_in_seconds = time_limit_s
    s2.parameters.num_workers = workers
    st2 = s2.Solve(m)
    if st2 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise CpsatError(f"CP-SAT stage 2 status {s2.StatusName(st2)}")
    starts = [s2.Value(T[i]) for i in dag.token_begin]
    return {"status": status, "stage2_status": s2.StatusName(st2), "ring_slots": S, "token_starts": starts,
            "period_ticks": _period(starts), "makespan_ticks": opt, "makespan_bound_ticks": bound,
            "wall_s": wall + s2.WallTime(),
            "load_issue": {k: s2.Value(v) for k, v in issue.items()}, "load_end": {k: s2.Value(v) for k, v in end.items()},
            "event_time": [s2.Value(t) for t in T]}


def ms(ticks: float) -> float:
    return ticks * 1000.0 / TICKS_HZ


def report(case: str = "p5_steady") -> dict:
    """Baseline vs Tick, ring-depth sweep and resource floors for one case (SIM-CPSAT, fixed ROM program order)."""
    from .calibration import calibrate
    from .resim import TokenSim
    c = calibrate(case)
    dag = extract(c)
    tick_ms = TokenSim(c, "none").run().ms()
    base = solve(dag)
    p0 = ms(base["period_ticks"])
    out = {"case": case, "label": "SIM-CPSAT", "tick_period_ms": tick_ms, "cpsat_period_ms": p0, "status": base["status"],
           "bound_equals_optimum": base["makespan_bound_ticks"] == base["makespan_ticks"],
           "pi_busy_ms_per_token": ms(sum(dag.load_ticks.values())) / 3.8,
           "ring": {S: ms(solve(dag, ring_slots=S)["period_ticks"]) - p0 for S in (4, 5, 6)}}
    free_pi = Dag(dag.events, dag.rsp_ticks, {k: 1 for k in dag.load_ticks}, dag.first_load, dag.last_load,
                  dag.preloaded, dag.isr_ticks, dag.ring_slots, dag.token_begin, dag.token_end)
    out["pi_free_floor_ms"] = ms(solve(free_pi)["period_ticks"])
    out["cpu_work_ms_per_token"] = ms(sum(e.work + e.post for e in dag.events)) / 4
    out["rsp_busy_ms_per_token"] = ms(sum(dag.rsp_ticks)) / 4
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(report(), indent=2))
