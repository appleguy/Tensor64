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

Known difference from Tick (v1): Tick preempts the CPU for `isr_ticks` at every PI completion (cost only when the CPU is working);
v1 charges no CPU time for ISRs and keeps the PI issue gap, so it is exact only when the CPU has slack (the PI-bound
baseline: period equal to the tick) and optimistic otherwise.

Scope (v2, `extract_hold` / `solve_hold`, below the v1 code): the SD hold program (`p5_sd8_hold_steady`) with the A2 deferred
router (`RouterPlacement(..., "defer", forced_at="pass_end")`). Two sets of discrete choices replace Tick's fixed rules:
  * SD service placement per token: which service hook hosts the SD job (token start, the pass-1 deadline, and with
    `hooks="sched"` every stage begin / RSP wait end / fence begin before the deadline). A non-deadline hook needs the PI idle
    when the CPU reaches it; the deadline hook waits for the PI in flight. The weight PI is held from the last PASS_END until
    the SD ends, so a late hook idles the PI.
  * Router chunk placement per token: how many of the 400 chunks run in each fence wait (the rest is forced at the last PASS_END),
    gating the next token's loads on their 40-chunk layer routes.
Every time is an exact max-plus function of those choices (the schedule is work-conserving: the CPU, RSP and PI never idle
voluntarily), so CP-SAT searches the choices and returns the optimum finish time. With the choices fixed to Tick's rules
(`sd="hold"`, `router="tick"`) it reproduces Tick's period. ISRs are charged to the CPU segment they land in by a fixed point
(`solve_hold_fixed_point`): solve, read where each PI completion lands, pin those charges, repeat until stable.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field

from .calibration import Calibration
from .trace import TICKS_HZ

SUPPORTED = {"TOKEN_BEG", "TOKEN_END", "STAGE_BEG", "STAGE_END", "CACHE_BEG", "CACHE_END", "RSP_SUBMIT", "RSP_WAIT_BEG",
             "RSP_WAIT_END", "FENCE_BEG", "FENCE_END", "PASS_BEG", "PASS_END"}
OVL_KINDS = {"OVL_ATTENTION", "OVL_FFN"}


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
    hook: str | None = None     # v2: SD service hook available at this event (token_start_idle | stage_checkpoint | rsp_gap | fence_poll | pass1_deadline)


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


def extract(c: Calibration, groups: int = 5, loops: int = 2, overlap_specs: dict | None = None) -> Dag:
    """`overlap_specs` (from `overlap_model.make_overlap`) enables the opt-in X5V6_OVERLAP program: each OVL_ATTENTION / OVL_FFN
    instruction is expanded into the same CPU work, RSP submit and RSP wait events `resim.TokenSim._ovl_run` executes (label
    SIM-CPSAT of a SIM-UNVALIDATED program; no physical overlap trace exists)."""
    if c.case != "p5_steady":
        raise CpsatError("v1 supports the non-SD p5_steady program only")
    bad = {i.kind for i in c.program} - SUPPORTED - (OVL_KINDS if overlap_specs is not None else set())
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
        elif k in OVL_KINDS:
            spec = overlap_specs[arg]

            def issue(ident: int) -> None:
                nonlocal acc
                if ident not in c.rsp_ticks:
                    raise CpsatError(f"uncalibrated RSP command {ident}")
                acc += spec.issue_overhead
                latest[ident] = len(rsp_ticks)
                rsp_ticks.append(c.rsp_ticks[ident])
                events.append(Event("rsp_submit", acc, cmd=latest[ident]))
                acc = 0

            def wait(ident: int) -> None:
                nonlocal acc
                if ident not in latest:
                    raise CpsatError(f"OVL RSP wait without submission: {ident}")
                events.append(Event("rsp_wait", acc, cmd=latest[ident]))
                acc = 0

            acc += spec.cpu_pre
            if spec.kind == "attention":     # mirrors TokenSim._ovl_run: K0 K1, then per head wait K, softmax, issue V, issue K(h+2), wait V(h-1)
                keys, vals = spec.ids[:8], spec.ids[8:]
                for ident in keys[:2]:
                    issue(ident)
                for h in range(8):
                    wait(keys[h])
                    acc += spec.cpu_chunks[h]
                    issue(vals[h])
                    if h + 2 < 8:
                        issue(keys[h + 2])
                    if h >= 1:
                        wait(vals[h - 1])
                wait(vals[-1])
            elif spec.kind == "ffn":         # all 14 commands first, then wait each up(c) and process chunk c
                for ident in spec.ids:
                    issue(ident)
                for i in range(7):
                    wait(spec.ids[2 * i + 1])
                    acc += spec.cpu_chunks[i]
            else:
                raise CpsatError(f"unknown overlap operation {spec.kind}")
            acc += spec.cpu_finish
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
    return (starts[3] - starts[1]) / 2 if len(starts) >= 4 else float("nan")   # steady period needs tokens 1..3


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


# ======================================================================================================================
# v2: SD service placement and router chunk placement as discrete choices (hold program, SIM-CPSAT)
# ======================================================================================================================
SUPPORTED_HOLD = SUPPORTED | {"SD_JOB_BEG", "SD_JOB_END", "SD_DEADLINE_HIT", "ENGRAM_BEG", "ENGRAM_END"}


@dataclass
class TokenIdx:
    begin: int = -1
    deadline: int = -1
    anchor: int = -1
    pass_end: int = -1
    forced_done: int = -1
    end: int = -1
    fences: list[int] = field(default_factory=list)   # fence events after the router anchor (chunks run in their waits)
    hooks: list[int] = field(default_factory=list)    # SD service candidates in program order: begin, [sched hooks], deadline
    hook_ordinals: dict[int, int] = field(default_factory=dict)  # trace Instruction.ordinal -> eligible hook event


@dataclass
class HoldDag:
    events: list[Event]
    rsp_ticks: list[int]
    load_ticks: dict[int, int]
    base: int                  # first load id of token 0 (base and base+1 are preloaded)
    first_load: int            # lowest PI load issued in the window
    last_load: int             # exclusive
    loads_per_token: int
    isr_ticks: int
    sd_ticks: int
    ring_slots: int
    chunk_cum: list[int]       # CPU ticks of the first n router chunks, n = 0..chunks per job
    chunks_per_layer: int
    tokens: list[TokenIdx]


@dataclass
class IsrPins:
    """CPU ISR charges: PI completions landing in a CPU work segment (event -> count) or in an RSP wait (event -> load ids)."""
    work: dict[int, int] = field(default_factory=dict)
    wait: dict[int, tuple[int, ...]] = field(default_factory=dict)
    fence: dict[int, tuple[int, ...]] = field(default_factory=dict)

    def key(self):
        return (tuple(sorted(self.work.items())), tuple(sorted(self.wait.items())),
                tuple(sorted(self.fence.items())))


def extract_hold(c: Calibration, router: dict, hooks: str = "hold", groups: int = 5, loops: int = 2) -> HoldDag:
    """Event DAG of the SD hold program. `router` is `router_calibration(P1G, P2G)`; `hooks` = "hold" (token start + deadline
    only, Tick's hold policy) or "sched" (also every stage begin / RSP wait end / fence begin of timed tokens before the deadline)."""
    if c.case not in ("p5_sd8_hold_steady", "synthetic_sd8_hold"):
        raise CpsatError("v2 supports the p5_sd8_hold_steady program or synthetic_sd8_hold only")
    bad = {i.kind for i in c.program} - SUPPORTED_HOLD
    if bad:
        raise CpsatError(f"unsupported instruction kinds: {sorted(bad)}")
    if hooks not in ("hold", "sched"):
        raise CpsatError(f"unknown hooks {hooks!r}")
    loads = 2 * groups
    base = 124 * loads
    last_pass = loads * loops - 1
    anchors = set(router["anchor_indices"])
    events: list[Event] = []
    rsp_ticks: list[int] = []
    latest: dict[int, int] = {}
    toks: list[TokenIdx] = []
    cur: TokenIdx | None = None
    token, acc, prologue = -1, 0, False
    for ins in c.program:
        acc += ins.delay
        k, arg = ins.kind, ins.arg
        if ins.ordinal in anchors:
            cur.anchor = len(events)
            events.append(Event("anchor", acc, token=token)); acc = 0
        sched_hook = hooks == "sched" and prologue and token > 0
        if k == "TOKEN_BEG":
            token, cur, prologue = arg, TokenIdx(), True
            toks.append(cur)
            cur.begin = len(events); cur.hooks.append(cur.begin)
            cur.hook_ordinals[ins.ordinal] = cur.begin
            events.append(Event("token_beg", acc, token=arg, hook="token_start_idle")); acc = 0
        elif k == "SD_JOB_BEG":
            cur.deadline = len(events); cur.hooks.append(cur.deadline)
            cur.hook_ordinals[ins.ordinal] = cur.deadline
            events.append(Event("sd_deadline", acc, token=token, hook="pass1_deadline")); acc = 0
            prologue = False
        elif k == "STAGE_BEG" and sched_hook:
            cur.hooks.append(len(events))
            cur.hook_ordinals[ins.ordinal] = len(events)
            events.append(Event("hook", acc, token=token, hook="stage_checkpoint")); acc = 0
        elif k == "FENCE_BEG" and sched_hook:
            cur.hooks.append(len(events))
            cur.hook_ordinals[ins.ordinal] = len(events)
            events.append(Event("hook", acc, token=token, hook="fence_poll")); acc = 0
        elif k == "RSP_SUBMIT":
            if arg not in c.rsp_ticks:
                raise CpsatError(f"uncalibrated RSP command {arg}")
            latest[arg] = len(rsp_ticks)
            rsp_ticks.append(c.rsp_ticks[arg])
            events.append(Event("rsp_submit", acc, cmd=latest[arg], token=token)); acc = 0
        elif k == "RSP_WAIT_END":
            if arg not in latest:
                raise CpsatError(f"RSP wait without submission: {arg}")
            if sched_hook:
                cur.hooks.append(len(events))
                cur.hook_ordinals[ins.ordinal] = len(events)
            events.append(Event("rsp_wait", acc, cmd=latest[arg], token=token, hook="rsp_gap" if sched_hook else None)); acc = 0
        elif k == "FENCE_END":
            if cur.anchor >= 0 and arg >= base + 2:
                cur.fences.append(len(events))
            events.append(Event("fence", acc, load=arg, token=token)); acc = c.fence_overhead   # poll overhead is CPU work after the fence
        elif k == "PASS_BEG":
            rel = None
            prev = arg - 1
            if arg and (prev // 2) % loops == loops - 1:
                rel = base + loads * token + (prev // (2 * loops)) * 2 + (prev % 2)
            events.append(Event("pass_beg", acc, release=rel, token=token)); acc = 0
        elif k == "PASS_END" and arg == last_pass:
            cur.pass_end = len(events)
            events.append(Event("pass_end", acc, token=token)); acc = 0
            cur.forced_done = len(events)
            events.append(Event("forced_done", 0, token=token))
        elif k == "TOKEN_END":
            cur.end = len(events)
            events.append(Event("token_end", acc, release=base + loads * token + loads - 1, token=token)); acc = 0
    n_tok = len(toks)
    if n_tok != 4 or any(min(t.begin, t.deadline, t.anchor, t.pass_end, t.end) < 0 for t in toks):
        raise CpsatError("expected four tokens with begin, deadline, anchor, last pass end and end")
    cum = [n * router["chunk_ticks"] + min(n, router["chunk_remainder_ticks"]) for n in range(router["chunk_count"] + 1)]
    first, last = base + 2, base + n_tok * loads
    return HoldDag(events, rsp_ticks, {k: c.pi_ticks[k % loads] for k in range(first, last)}, base, first, last, loads,
                   c.isr_ticks, c.sd_ticks, 3, cum, router["per_layer_chunks"], toks)


def _window(dag: HoldDag, t: int, win: int) -> list[int]:
    """Loads near each token boundary, including forward prefetch candidates.

    Adjacent windows intentionally overlap. A load may cross more than one
    token hold before issue; solve_hold composes the gates in token order.
    """
    lo = dag.first_load if t == 0 else dag.base + dag.loads_per_token * t - 2
    span = max(win, dag.loads_per_token + 2)
    return list(range(max(lo, dag.first_load), min(lo + span, dag.last_load)))


def solve_hold(dag: HoldDag, *, sd: str = "hold", router: str = "tick", pins: IsrPins | None = None, win: int = 6,
               finish_ub: int | None = None, hint_sd: dict[int, int] | None = None, fix_sd: dict[int, int] | None = None,
               hint_all: list[int] | None = None, time_limit_s: float = 120.0, workers: int = 8,
               log_search: bool = False, solver_params: dict | None = None) -> dict:
    """One CP-SAT solve for fixed ISR pins. sd: "hold" = Tick's rule (service at token start iff the PI is idle then, else at the
    deadline), "free" = any hook. router: "tick" = greedy (every fence runs chunks until its PI load completes), "free" = any count.
    Minimises the finish time of the last token; all event times are exact functions of the choices.
    `finish_ub` (a known feasible finish) lets propagation bound every event time from above, which decides the
    reified comparisons without search; `hint_sd` maps token -> hook event of a known feasible solution. `fix_sd` pins the SD
    hook of the listed tokens (the model keeps all candidate variables, so its structure does not change). `hint_all` is the
    `values` list of an earlier solve of the same DAG and options: every variable is hinted, so the solver starts from a
    complete incumbent (an SD-only hint is not enough once `finish_ub` excludes the hinted solution's finish)."""
    from ortools.sat.python import cp_model
    if sd not in ("hold", "free") or router not in ("tick", "free"):
        raise CpsatError("sd must be hold|free and router tick|free")
    pins = pins or IsrPins()
    m = cp_model.CpModel()
    ev, isr, sdt, L = dag.events, dag.isr_ticks, dag.sd_ticks, dag.loads_per_token
    E, nt = len(ev), len(dag.tokens)
    cum, full = dag.chunk_cum, len(dag.chunk_cum) - 1
    H = 2 * (sum(e.work for e in ev) + sum(dag.rsp_ticks) + sum(dag.load_ticks.values()) + nt * (sdt + cum[-1])
             + isr * (len(dag.load_ticks) + sum(pins.work.values()) + 50)) + 1
    S = [m.NewIntVar(0, H, f"S{i}") for i in range(E)]
    A = [m.NewIntVar(0, H, f"A{i}") for i in range(E)]
    T = [m.NewIntVar(0, H, f"T{i}") for i in range(E)]
    K = list(range(dag.first_load, dag.last_load))
    ready = {k: m.NewIntVar(0, H, f"r{k}") for k in K}
    issue = {k: m.NewIntVar(0, H, f"i{k}") for k in K}
    end = {k: m.NewIntVar(0, H, f"e{k}") for k in K}
    cs = [m.NewIntVar(0, H, f"cs{c}") for c in range(len(dag.rsp_ticks))]
    ce = [m.NewIntVar(0, H, f"ce{c}") for c in range(len(dag.rsp_ticks))]
    rel_ev = _release_index(dag)

    # ---- SD choice variables ---------------------------------------------------------------------------------------
    x: dict[tuple[int, int], object] = {}
    s_t = [m.NewIntVar(0, H, f"s{t}") for t in range(nt)]
    hs = [None] + [A[dag.tokens[t - 1].pass_end] for t in range(1, nt)]   # hold starts at the previous token's last PASS_END
    sd_after: dict[int, list] = defaultdict(list)                         # event p -> [(token, x var)]
    pre: dict[int, object] = {}
    pe_term: dict[int, object] = {}
    win_of = {t: _window(dag, t, win) for t in range(nt)}
    admission = {k: ready[k] for k in K}  # composed hold gates; never equate issue to multiple SD windows
    for t, tk in enumerate(dag.tokens):
        cand = [tk.begin, tk.deadline] if sd == "hold" else tk.hooks
        for p in cand:
            x[t, p] = m.NewBoolVar(f"x{t}_{p}")
            sd_after[p].append((t, x[t, p]))
        m.AddExactlyOne(x[t, p] for p in cand)
        # loads of the window: pre (issued before the hold), in hold (issue at SD end) or post (ready after SD end)
        dl_terms = [A[tk.deadline]]
        for k in win_of[t]:
            pr, po = m.NewBoolVar(f"pre{k}"), m.NewBoolVar(f"post{k}")
            if t == 0:
                m.Add(pr == 0)
            else:
                # The final pass's PASS_BEG can retire the last slot and
                # issue the preceding token's last load before PASS_END
                # asserts hold at the very same CP0 tick. Only that tail
                # load gets a pre-hold same-tick release exception, and
                # only if the earlier PI's ISR admission gap has ended.
                tail = k == dag.base + L * t + 1
                if tail:
                    earlier = m.NewBoolVar(f"tail_pi_early_t{t}_k{k}")
                    m.Add(end[k - 1] + isr < hs[t]).OnlyEnforceIf(earlier)
                    m.Add(end[k - 1] + isr >= hs[t]).OnlyEnforceIf(earlier.Not())
                    m.Add(pr == 0).OnlyEnforceIf(earlier.Not())
                    m.Add(admission[k] <= hs[t]).OnlyEnforceIf([pr, earlier])
                    m.Add(admission[k] >= hs[t] + 1).OnlyEnforceIf([pr.Not(), earlier])
                else:
                    m.Add(admission[k] <= hs[t] - 1).OnlyEnforceIf(pr)
                    m.Add(admission[k] >= hs[t]).OnlyEnforceIf(pr.Not())
            m.Add(ready[k] >= s_t[t] + sdt).OnlyEnforceIf(po)
            m.Add(ready[k] <= s_t[t] + sdt - 1).OnlyEnforceIf(po.Not())
            held = m.NewIntVar(0, H, f"held{k}")
            m.Add(held == s_t[t] + sdt).OnlyEnforceIf(pr.Not())
            m.Add(held == 0).OnlyEnforceIf(pr)
            after = m.NewIntVar(0, H, f"admitted_t{t}_k{k}")
            m.AddMaxEquality(after, [admission[k], held])
            admission[k] = after
            pt = m.NewIntVar(0, H, f"pe{k}")
            m.Add(pt == end[k] + isr).OnlyEnforceIf(pr)
            m.Add(pt == 0).OnlyEnforceIf(pr.Not())
            pre[k], pe_term[k] = pr, pt
            dl_terms.append(pt)
        dl_s = m.NewIntVar(0, H, f"dls{t}")
        m.AddMaxEquality(dl_s, dl_terms)
        for p in (tk.begin, tk.deadline) if sd == "hold" else tk.hooks:
            if p == tk.deadline:
                m.Add(s_t[t] == dl_s).OnlyEnforceIf(x[t, p])
            else:   # a non-deadline hook runs when the CPU reaches it and needs the PI idle then
                m.Add(s_t[t] == T[p]).OnlyEnforceIf(x[t, p])
                for k in win_of[t]:
                    # ROM nondeadline hooks check PI active, not whether its
                    # post-completion ISR admission gap has ended.
                    m.Add(end[k] <= T[p]).OnlyEnforceIf([x[t, p], pre[k]])
        if sd == "hold":   # Tick: service at the token start iff no PI load in flight then
            infl = []
            for k in win_of[t]:
                late = m.NewBoolVar(f"late{k}")
                m.Add(end[k] + isr > A[tk.begin]).OnlyEnforceIf(late)
                m.Add(end[k] + isr <= A[tk.begin]).OnlyEnforceIf(late.Not())
                f = m.NewBoolVar(f"infl{k}")
                m.AddBoolAnd([pre[k], late]).OnlyEnforceIf(f)
                m.AddBoolOr([pre[k].Not(), late.Not()]).OnlyEnforceIf(f.Not())
                infl.append(f)
            for f in infl:
                m.AddImplication(f, x[t, tk.deadline])
            m.AddBoolOr(infl + [x[t, tk.begin]])
    for k in K:
        m.Add(issue[k] == admission[k])

    # ---- router chunk variables --------------------------------------------------------------------------------------
    run_work: dict[int, object] = {}
    zf: dict[int, object] = {}
    Ncum: dict[int, object] = {}
    cwN: dict[int, object] = {}
    forced_work = {}
    gate: dict[int, object] = {}
    for t, tk in enumerate(dag.tokens):
        prev_N, prev_cw = 0, 0
        n_list = []
        for f in tk.fences:
            k = ev[f].load
            n = m.NewIntVar(0, full, f"n{f}")
            N = m.NewIntVar(0, full, f"N{f}")
            m.Add(N == (prev_N + n if n_list else n))
            z = m.NewBoolVar(f"z{f}")
            m.Add(n >= 1).OnlyEnforceIf(z)
            m.Add(n == 0).OnlyEnforceIf(z.Not())
            cw = m.NewIntVar(0, cum[-1], f"cw{f}")
            m.AddElement(N, cum, cw)
            idx = m.NewIntVar(0, full, f"idx{f}")
            m.Add(idx == N - z)
            cwb = m.NewIntVar(0, cum[-1], f"cwb{f}")
            m.AddElement(idx, cum, cwb)
            rw = m.NewIntVar(0, cum[-1], f"rw{f}")
            m.Add(rw == cw - (prev_cw if n_list else 0))
            m.Add(A[f] + (cwb - (prev_cw if n_list else 0)) + 1 <= end[k]).OnlyEnforceIf(z)   # each chunk starts before the PI completes
            if router == "tick":
                fu = m.NewBoolVar(f"fu{f}")
                m.Add(N == full).OnlyEnforceIf(fu)
                m.Add(A[f] + rw >= end[k]).OnlyEnforceIf(fu.Not())
            run_work[f], zf[f], Ncum[f], cwN[f] = rw, z, N, cw
            prev_N, prev_cw = N, cw
            n_list.append(f)
        fw = m.NewIntVar(0, cum[-1], f"fw{t}")
        m.Add(fw == cum[-1] - (prev_cw if n_list else 0))
        forced_work[t] = fw
        # gates of the next token's loads: load m needs the first (m+1)*chunks_per_layer chunks done
        if t + 1 < nt:
            for mm in range(L):
                k = dag.base + L * (t + 1) + mm
                if k not in ready or dag.chunks_per_layer == 0:
                    continue
                C = (mm + 1) * dag.chunks_per_layer
                gate[k] = m.NewIntVar(0, H, f"g{k}")
                lts = []
                for f in tk.fences:
                    lt = m.NewBoolVar(f"lt{k}_{f}")
                    m.Add(Ncum[f] >= C).OnlyEnforceIf(lt)
                    m.Add(Ncum[f] <= C - 1).OnlyEnforceIf(lt.Not())
                    lts.append(lt)
                for j, f in enumerate(tk.fences):
                    lits = [lts[j]] + ([lts[j - 1].Not()] if j else [])
                    m.Add(gate[k] == A[f] + cum[C] - (cwN[tk.fences[j - 1]] if j else 0)).OnlyEnforceIf(lits)
                if lts:
                    m.Add(gate[k] == T[tk.forced_done]).OnlyEnforceIf(lts[-1].Not())
                else:
                    m.Add(gate[k] == T[tk.forced_done])

    # ---- CPU timeline --------------------------------------------------------------------------------------------------
    sd_end = {}
    for p, lst in sd_after.items():
        for t, xv in lst:
            v = m.NewIntVar(0, H, f"sde{t}_{p}")
            m.Add(v == s_t[t] + sdt).OnlyEnforceIf(xv)
            m.Add(v == 0).OnlyEnforceIf(xv.Not())
            sd_end.setdefault(p, []).append(v)
    tok_of_forced = {tk.forced_done: t for t, tk in enumerate(dag.tokens)}
    for i, e in enumerate(ev):
        if i == 0:
            m.Add(S[0] == 0)
        else:
            m.AddMaxEquality(S[i], [T[i - 1]] + sd_end.get(i - 1, []))
        extra = forced_work[tok_of_forced[i]] if i in tok_of_forced else 0
        m.Add(A[i] == S[i] + e.work + isr * pins.work.get(i, 0) + extra)
        if e.kind == "rsp_wait":
            m.AddMaxEquality(T[i], [A[i], ce[e.cmd]] + [end[k] + isr for k in pins.wait.get(i, ())])
        elif e.kind == "fence" and e.load >= dag.first_load:
            k = e.load
            if i in zf:
                m.AddMaxEquality(T[i], [A[i], end[k] + isr,
                    A[i] + run_work[i] + isr * (zf[i] + len(pins.fence.get(i, ())) )])
            else:
                m.AddMaxEquality(T[i], [A[i], end[k] + isr])
        else:
            m.Add(T[i] == A[i])
        if e.kind == "rsp_submit":
            m.AddMaxEquality(cs[e.cmd], [T[i]] + ([ce[e.cmd - 1]] if e.cmd else []))
    for c in range(len(dag.rsp_ticks)):
        m.Add(ce[c] == cs[c] + dag.rsp_ticks[c])

    # ---- weight PI ---------------------------------------------------------------------------------------------------
    for k in K:
        terms = []
        if k > dag.first_load:
            terms.append(end[k - 1] + isr)
        if (k - 3) in rel_ev:
            terms.append(T[rel_ev[k - 3]])
        if k in gate:
            terms.append(gate[k])
        if terms:
            m.AddMaxEquality(ready[k], terms)
        else:
            m.Add(ready[k] == 0)
        m.Add(end[k] == issue[k] + dag.load_ticks[k])

    finish = T[dag.tokens[-1].end]
    if finish_ub is not None:
        m.Add(finish <= finish_ub)
    for (t, p), xv in x.items():
        if fix_sd is not None and t in fix_sd:
            m.Add(xv == int(fix_sd[t] == p))
        if hint_sd is not None and hint_all is None:   # a full hint already covers the SD variables (duplicates are invalid)
            m.AddHint(xv, int(hint_sd.get(t) == p))
    if hint_all is not None:
        if len(hint_all) != len(m.Proto().variables):
            raise CpsatError("hint_all comes from a model with a different structure")
        for i, v in enumerate(hint_all):
            m.AddHint(m.GetIntVarFromProtoIndex(i), v)
    m.Minimize(finish)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit_s
    s.parameters.num_workers = workers
    s.parameters.log_search_progress = log_search
    # Probing and symmetry detection dominate presolve on the sched model (> 70 s of a 74 s budget with them, 7.5 s without) and
    # change no constraint, so they are off by default.
    for key, v in {"cp_model_probing_level": 0, "symmetry_level": 0, **(solver_params or {})}.items():
        setattr(s.parameters, key, v)
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise CpsatError(f"CP-SAT status {s.StatusName(st)}")
    val = s.Value
    starts = [val(A[tk.begin]) for tk in dag.tokens]
    sd_choice = {}
    for (t, p), xv in x.items():
        if val(xv):
            sd_choice[t] = {"event": p, "hook": ev[p].hook, "start_tick": val(s_t[t])}
    chunks = {}
    for t, tk in enumerate(dag.tokens):
        in_fence = sum(val(Ncum[f]) - (val(Ncum[tk.fences[j - 1]]) if j else 0) for j, f in enumerate(tk.fences))
        last = val(Ncum[tk.fences[-1]]) if tk.fences else 0
        chunks[t] = {"job_for_token": t + 1, "in_fence_waits": last, "forced": full - last}
        del in_fence
    return {"status": s.StatusName(st), "makespan_ticks": val(finish), "makespan_bound_ticks": s.BestObjectiveBound(),
            "token_starts": starts, "period_ticks": _period(starts), "sd": sd_choice, "chunks": chunks, "wall_s": s.WallTime(),
            "S": [val(v) for v in S], "A": [val(v) for v in A], "T": [val(v) for v in T],
            "load_issue": {k: val(v) for k, v in issue.items()}, "load_end": {k: val(v) for k, v in end.items()},
            "rsp_end": [val(v) for v in ce],
            "fence_run_work": {i: val(v) for i, v in run_work.items()},
            "forced_cpu_work": {tk.forced_done: val(forced_work[t])
                                for t, tk in enumerate(dag.tokens)},
            "pre": {k: bool(val(v)) for k, v in pre.items()},
            "values": [val(m.GetIntVarFromProtoIndex(i)) for i in range(len(m.Proto().variables))]}


def landings(dag: HoldDag, sol: dict) -> IsrPins:
    """Where each PI completion lands on the CPU timeline of a solution: in a work segment (ISR extends it) or in an RSP wait."""
    S, A, T = sol["S"], sol["A"], sol["T"]
    work, wait, fence = defaultdict(int), defaultdict(list), defaultdict(list)
    for k, e in sorted(sol["load_end"].items()):
        # At equal ticks COMPLETE precedes CPU. Attribute an ISR to
        # the preceding CPU segment rather than its successor.
        i = bisect_left(S, e) - 1
        if i < 0:
            continue
        # Earlier speculative ISR pins can artificially extend CPU work past
        # its actual end. Reconstruct work progress from *earlier* completions
        # rather than treating that extension as evidence for the pin itself.
        # forced_done has zero static work but executes the entire remaining
        # router_finish() CPU chunk loop. Omitting it loses interrupts in the
        # forced block and produces an optimistic next-token start.
        base_work = dag.events[i].work + sol["forced_cpu_work"].get(i, 0)
        unpinned_end = S[i] + base_work + dag.isr_ticks * work.get(i, 0)
        if e <= A[i] and e <= unpinned_end:
            work[i] += 1
        elif (e <= A[i] and e > unpinned_end and i + 1 < len(dag.events)
              and dag.events[i + 1].kind == "rsp_wait"
              and e <= sol["rsp_end"][dag.events[i + 1].cmd]):
            # The work ends before this completion. Without the speculative
            # work pin, the following RSP wait begins early enough to accept
            # the interrupt. This repairs a self-consistent false fixed point.
            wait[i + 1].append(k)
        elif (dag.events[i].kind == "rsp_wait"
              and e <= max(A[i], sol["rsp_end"][dag.events[i].cmd])):
            # An ISR cannot extend a wait that has already ended. Using T[i]
            # here is circular: T[i] may include the very ISR being classified.
            wait[i].append(k)
        elif (dag.events[i].kind == "fence" and i in sol["fence_run_work"]
              and sol["fence_run_work"][i] > 0
              and k != dag.events[i].load
              and A[i] < e <= min(T[i], A[i] + sol["fence_run_work"][i] + dag.isr_ticks *
                                   (1 + len(fence.get(i, ()))))):
            # Additional PI completions can interrupt router chunks executed
            # inside a fence. The target load's one ISR is already included
            # by the fence's existing z variable; count other loads here.
            fence[i].append(k)
    return IsrPins(dict(work), {i: tuple(v) for i, v in wait.items()},
                   {i: tuple(v) for i, v in fence.items()})


def _solve_hold_incremental_pins(dag: HoldDag, *, max_iter: int | None = None, **kw) -> dict:
    """Fallback for Tick-rule fixed schedules where an all-at-once ISR pin set
    is infeasible: admit one earlier event's ISR at a time, re-solve, and
    classify anew. Do not accept a schedule unless *all* pins stabilize.
    No Tick timestamps or policy decisions enter this solver.
    """
    limit = max_iter or 3 * (len(dag.load_ticks) + 1)
    pins = IsrPins()
    history = []
    seen = set()
    for iteration in range(1, limit + 1):
        sol = solve_hold(dag, pins=pins, **kw)
        history.append({"iteration": iteration, "makespan_ticks": sol["makespan_ticks"],
                        "period_ticks": sol["period_ticks"]})
        new = landings(dag, sol)
        if new.key() == pins.key():
            sol.update(isr_converged=True, isr_iterations=iteration,
                       isr_pins=pins, isr_history=history, tick_rule=None,
                       isr_admission="incremental")
            return sol
        if pins.key() in seen:
            raise CpsatError("incremental ISR pin admission cycled without a fixed point")
        seen.add(pins.key())
        missing = []
        for i, n in new.work.items():
            if n > pins.work.get(i, 0):
                missing.append((i, 0, None))
        for i, loads in new.wait.items():
            for k in loads:
                if k not in pins.wait.get(i, ()):
                    missing.append((i, 1, k))
        for i, loads in new.fence.items():
            for k in loads:
                if k not in pins.fence.get(i, ()):
                    missing.append((i, 2, k))
        if not missing:
            raise CpsatError("incremental ISR pins contain stale assignments")
        i, kind, k = min(missing)
        work = dict(pins.work)
        wait = dict(pins.wait)
        fence = dict(pins.fence)
        if kind == 0:
            work[i] = work.get(i, 0) + 1
        elif kind == 1:
            wait[i] = tuple(sorted(set(wait.get(i, ()) + (k,))))
        else:
            fence[i] = tuple(sorted(set(fence.get(i, ()) + (k,))))
        pins = IsrPins(work, wait, fence)
    raise CpsatError("incremental ISR pin admission did not stabilize")


def _solve_hold_bootstrap_sched(dag: HoldDag, *, max_iter: int = 16, **kw) -> dict:
    """Find the independent Tick-rule fixed-hook Sched schedule when an ISR-free
    solve at the requested Sched hook is infeasible. Bootstrap from the
    unconstrained Hold timeline, which is always an independent CP-SAT
    schedule, then re-solve at the requested hooks until ISR pins stabilize.
    """
    base_kw = {k: v for k, v in kw.items() if k not in
               ("sd", "fix_sd", "hint_sd", "hint_all", "finish_ub", "pins")}
    base = solve_hold(dag, sd="hold", pins=IsrPins(), **base_kw)
    pins = landings(dag, base)
    seen = set()
    history = []
    for iteration in range(1, max_iter + 1):
        sol = solve_hold(dag, pins=pins, **kw)
        history.append({"iteration": iteration, "makespan_ticks": sol["makespan_ticks"],
                        "period_ticks": sol["period_ticks"]})
        new = landings(dag, sol)
        if new.key() == pins.key():
            sol.update(isr_converged=True, isr_iterations=iteration,
                       isr_pins=pins, isr_history=history, tick_rule=None,
                       isr_admission="hold-bootstrap")
            return sol
        if new.key() in seen:
            raise CpsatError("bootstrap Sched ISR pins cycled")
        seen.add(pins.key())
        pins = new
    raise CpsatError("bootstrap Sched ISR pins did not stabilize")


def solve_hold_fixed_point(dag: HoldDag, *, max_iter: int = 8, warm: bool = True, **kw) -> dict:
    """ISR charges as a fixed point: solve with the current pins, re-read the landings from the solution, repeat until the pins
    reproduce themselves. With free choices (`sd="free"` or `router="free"`) the Tick-rule solution is solved first and its
    finish (plus a small margin for pin changes) bounds the search; its SD hooks seed the hint. Returns the final solution plus
    `isr_converged`, `isr_iterations` and, when warm-started, the Tick-rule solution as `tick_rule`."""
    tick_rule = None
    if warm and (kw.get("sd", "hold") == "free" or kw.get("router", "tick") == "free"):
        base_kw = {k: v for k, v in kw.items() if k not in ("sd", "router", "finish_ub", "hint_sd")}
        tick_rule = solve_hold_fixed_point(dag, max_iter=max_iter, warm=False, sd="hold", router="tick", **base_kw)
        fix = {t: v["event"] for t, v in tick_rule["sd"].items()}
        # anchor: the Tick-rule schedule re-solved in the FREE model (same structure), so all its variables can seed the search
        anchor_kw = {k: v for k, v in kw.items() if k not in ("finish_ub", "hint_sd", "fix_sd", "hint_all")}
        anchor = solve_hold(dag, pins=tick_rule["isr_pins"], fix_sd=fix, **anchor_kw)
        kw = dict(kw, hint_sd=fix, hint_all=anchor["values"])
        if kw.get("finish_ub") is None:
            kw["finish_ub"] = tick_rule["makespan_ticks"] + 20 * dag.isr_ticks
    pins, seen, history = (tick_rule["isr_pins"] if tick_rule else IsrPins()), [], []   # the hint is exactly feasible only under its own pins
    for it in range(1, max_iter + 1):
        try:
            sol = solve_hold(dag, pins=pins, **kw)
        except CpsatError as exc:
            # A simultaneous pin update can land in a contradictory schedule
            # because later PI completions move after earlier ISRs are charged.
            # Rebuild causally rather than silently ignoring any interrupt.
            if ("INFEASIBLE" not in str(exc) or warm or
                    kw.get("router", "tick") != "tick" or
                    not (kw.get("sd", "hold") == "hold" or kw.get("fix_sd") is not None)):
                raise
            if kw.get("sd") == "free" and kw.get("fix_sd") is not None and it == 1:
                return _solve_hold_bootstrap_sched(dag, **kw)
            return _solve_hold_incremental_pins(dag, **kw)
        history.append({"iteration": it, "makespan_ticks": sol["makespan_ticks"], "period_ticks": sol["period_ticks"]})
        new = landings(dag, sol)
        sol["isr_iterations"], sol["isr_pins"], sol["tick_rule"], sol["isr_history"] = it, pins, tick_rule, history
        if new.key() == pins.key():
            sol["isr_converged"] = True
            return sol
        if new.key() in seen:
            sol["isr_converged"] = False   # the pin sets cycle: the optimum depends on the assumed ISR landings (see isr_history)
            return sol
        seen.append(pins.key())
        pins = new
    sol["isr_converged"] = False
    return sol


HOLD_MODES = {   # name -> (hooks, sd, router): which choices CP-SAT is free to make
    "tick_rule": ("hold", "hold", "tick"),
    "hold_hooks_free_sd": ("hold", "free", "tick"),
    "hold_hooks_free_sd_router": ("hold", "free", "free"),
    "sched_hooks_free_sd": ("sched", "free", "tick"),
    "sched_hooks_free_sd_router": ("sched", "free", "free"),
}


def report_hold(time_limit_s: float = 3600.0, modes: tuple[str, ...] = tuple(HOLD_MODES)) -> dict:
    """Tick hold p5 (A2 deferred router, freeze a2_pifast_v2_passend calibration P1G + P2G) against CP-SAT in every mode of
    `HOLD_MODES` (SIM-CPSAT vs SIM-TICK). Per mode: period, status and proven bound, headroom against Tick's hold and sched
    policies, the SD hook chosen per token (us after token begin) and the router chunk counts. Long solves are fine: the
    limit is per CP-SAT call (an ISR fixed point makes several), and a bound that is not closed is reported, never hidden."""
    from .calibration import calibrate
    from .freeze_c import CROOT, P1, P2
    from .resim import TokenSim
    from .router_extension import RouterPlacement, router_calibration
    c1 = calibrate("p5_sd8_hold_steady", capture_root=CROOT, sessions=P1)
    c2 = calibrate("p5_sd8_hold_steady", capture_root=CROOT, sessions=P2)
    rt = router_calibration(c1, c2)

    def tick(policy: str, **kw):
        sim = TokenSim(c1, policy, extension=RouterPlacement(rt, "defer", forced_at="pass_end"), **kw)
        return sim.run(), sim
    t_hold, _ = tick("hold", stage_check=False)
    t_sched, sim_sched = tick("sched", stage_check=True)
    us = TICKS_HZ / 1e6
    out = {"label": "SIM-CPSAT vs SIM-TICK", "case": "p5_sd8_hold_steady", "calibration": "P1G+P2G (freeze a2_pifast_v2_passend)",
           "tick_hold_ms": t_hold.ms(), "tick_sched_ms": t_sched.ms(),
           "tick_sched_sd": [{"token": r["token"], "reason": r["reason"],
                              "us_after_token_begin": round((r["start_tick"] - t_sched.token_starts[min(r["token"], 3)]) / us)}
                             for r in sim_sched.sd_service_records],
           "modes": {}}
    dags: dict[str, HoldDag] = {}
    for name in modes:
        hooks, sd, router = HOLD_MODES[name]
        dag = dags.setdefault(hooks, extract_hold(c1, rt, hooks=hooks))
        sol = solve_hold_fixed_point(dag, sd=sd, router=router, time_limit_s=time_limit_s)
        row = {"hooks": hooks, "sd": sd, "router": router, "status": sol["status"],
               "proven_optimal": sol["makespan_bound_ticks"] == sol["makespan_ticks"],
               "period_ms": ms(sol["period_ticks"]), "makespan_ticks": sol["makespan_ticks"],
               "makespan_bound_ticks": sol["makespan_bound_ticks"],
               "headroom_vs_tick_hold_ms": t_hold.ms() - ms(sol["period_ticks"]),
               "headroom_vs_tick_sched_ms": t_sched.ms() - ms(sol["period_ticks"]),
               "isr_converged": sol["isr_converged"], "isr_iterations": sol["isr_iterations"], "wall_s": sol["wall_s"],
               "isr_period_range_ms": [ms(min(h["period_ticks"] for h in sol["isr_history"])), ms(max(h["period_ticks"] for h in sol["isr_history"]))],
               "sd_choice": {t: {"hook": v["hook"], "us_after_token_begin": round((v["start_tick"] - sol["token_starts"][t]) / us)}
                             for t, v in sol["sd"].items()},
               "chunks": {t: [v["in_fence_waits"], v["forced"]] for t, v in sol["chunks"].items()}}
        if name == "tick_rule":
            row["token_start_diff_vs_tick_hold_ticks"] = [a - b for a, b in zip(sol["token_starts"], t_hold.token_starts)]
        out["modes"][name] = row
    return out


@dataclass(frozen=True)
class ResourceChoice:
    """One explicitly priced implementation; ticks are service, not wall time."""
    name: str
    ticks: int
    resources: tuple[str, ...]


@dataclass(frozen=True)
class ChoiceTask:
    name: str
    choices: tuple[ResourceChoice, ...]
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class BufferLease:
    """A buffer remains live from the issue task's start to release task's end."""
    issue: str
    release: str
    bytes: int


def solve_resource_choices(tasks, leases=(), *, memory_limit, fixed_bytes=0,
                           top=3, time_limit_s=10.0, workers=1, lease_groups=()):
    """Optimize an explicitly priced DAG; returns distinct implementation assignments.

    Units are arbitrary integer ticks. PI and SP DMA must be separate resources;
    use an additional common resource when a measured contention model warrants it.
    A lease covers DMA and all use, not just the transfer. A result is conditional
    on caller-supplied timings and dependencies: no calibration is implied.
    No promise of global top-k is made if any solve is only FEASIBLE.
    """
    from ortools.sat.python import cp_model
    from .resource_dag import Task, _validate

    if not tasks or type(top) is not int or top < 1:
        raise CpsatError('nonempty tasks and positive top required')
    if (type(memory_limit) is not int or type(fixed_bytes) is not int or
            not 0 <= fixed_bytes <= memory_limit or time_limit_s <= 0 or workers < 1):
        raise CpsatError('invalid memory budget, worker count, or time limit')
    resources = set()
    for task in tasks:
        if not task.choices:
            raise CpsatError('task without alternatives: ' + task.name)
        if len({c.name for c in task.choices}) != len(task.choices):
            raise CpsatError('duplicate choice: ' + task.name)
        for c in task.choices:
            if not c.name or type(c.ticks) is not int or c.ticks <= 0:
                raise CpsatError('invalid choice for ' + task.name)
            if len(c.resources) != len(set(c.resources)):
                raise CpsatError('duplicate resource for ' + task.name)
            resources.update(c.resources)
    _validate([Task(t.name, 1, (), t.depends_on) for t in tasks],
              {r: 1 for r in resources})
    names = {t.name for t in tasks}
    for lease in leases:
        if lease.issue not in names or lease.release not in names or type(lease.bytes) is not int or lease.bytes <= 0:
            raise CpsatError('invalid buffer lease')
    horizon = sum(max(c.ticks for c in t.choices) for t in tasks)
    model = cp_model.CpModel()
    starts, ends, choices, by_resource = {}, {}, {}, defaultdict(list)
    for t in tasks:
        starts[t.name] = model.NewIntVar(0, horizon, t.name + '_start')
        ends[t.name] = model.NewIntVar(0, horizon, t.name + '_end')
        opts = []
        for c in t.choices:
            present = model.NewBoolVar(t.name + '_' + c.name)
            interval = model.NewOptionalIntervalVar(starts[t.name], c.ticks,
                                                     ends[t.name], present,
                                                     t.name + '_' + c.name + '_span')
            for r in c.resources:
                by_resource[r].append(interval)
            opts.append(present)
        model.AddExactlyOne(opts)
        choices[t.name] = opts
    for intervals in by_resource.values():
        model.AddNoOverlap(intervals)
    for t in tasks:
        for dep in t.depends_on:
            model.Add(starts[t.name] >= ends[dep])
    buf_spans, demands = [], []
    for i, lease in enumerate(leases):
        duration = model.NewIntVar(0, horizon, f'lease_{i}_duration')
        model.Add(duration == ends[lease.release] - starts[lease.issue])
        buf_spans.append(model.NewIntervalVar(starts[lease.issue], duration,
                                             ends[lease.release], f'lease_{i}'))
        demands.append(lease.bytes)
    if buf_spans:
        model.AddCumulative(buf_spans, demands, memory_limit - fixed_bytes)
    for group in lease_groups:
        if len(set(group)) != len(group) or any(type(i) is not int or not 0 <= i < len(buf_spans) for i in group):
            raise CpsatError('invalid exclusive lease group')
        model.AddNoOverlap([buf_spans[i] for i in group])
    end = model.NewIntVar(0, horizon, 'makespan')
    model.AddMaxEquality(end, list(ends.values()))
    model.Minimize(end)
    results = []
    for _ in range(top):
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit_s
        solver.parameters.num_search_workers = workers
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            if status != cp_model.INFEASIBLE:
                raise CpsatError('CP-SAT: ' + solver.StatusName(status))
            break
        selected = {t.name: next(i for i, b in enumerate(choices[t.name]) if solver.Value(b)) for t in tasks}
        spans = {t.name: {'start': solver.Value(starts[t.name]), 'end': solver.Value(ends[t.name]),
                          'choice': t.choices[selected[t.name]].name,
                          'resources': t.choices[selected[t.name]].resources} for t in tasks}
        busy = {r: sum(t.choices[selected[t.name]].ticks for t in tasks
                       if r in t.choices[selected[t.name]].resources) for r in resources}
        results.append({'makespan_ticks': solver.Value(end), 'bound_ticks': solver.BestObjectiveBound(),
                        'optimal': status == cp_model.OPTIMAL, 'spans': spans,
                        'busy_ticks': busy, 'evidence': 'SIM-UNVALIDATED'})
        model.AddBoolOr([choices[t.name][selected[t.name]].Not() for t in tasks])
    return results

def search_lean(*, slots=3, top=3, time_limit_s=10, workers=4, fast=True,
                extra_prefetch_bytes=0, allow_above_strict=False):
    """Search a coarse one-token lean DAG, not a correctness-certified runtime.

    Uniform service, unrestricted prefetch ordering and the PI-chain-as-service
    approximation are intentional optimistic assumptions. FIFO/ISR, router
    publication, SD, per-transfer switching, inter-token state, bus contention,
    and independent SP/RSP costs are not identified by the busy bins. Buffer
    bytes are inferred from the difference in sampled high-water, not a map.
    Results are conditional solver makespans, NOT whole-token predictions.
    """
    from .lean_runtime import BINS_MS, FAST_RATIO, LEAN_HIGHWATER, STRICT, calibrate
    if slots not in (2, 3):
        raise CpsatError('only measured two/three slot layouts are available')
    # Milliticks = microseconds, so one returned tick is 0.001 ms.
    pi = round((BINS_MS[2] + BINS_MS[3]) / 10 * 1000)
    cpu = (BINS_MS[0] + BINS_MS[2]) / 20 * 1000
    wait = (BINS_MS[1] + BINS_MS[3]) / 20 * 1000
    f = calibrate()['cpu_before_fraction']
    before, after = round(cpu*f), round(cpu*(1-f))
    # Split is a placeholder; physical counters do not identify these parts.
    sp = round(wait/2)
    rsp = round(wait) - sp
    slot_bytes = 1_378_704  # sampled 3-slot minus sampled 2-slot high-water
    fixed = LEAN_HIGHWATER - 3 * slot_bytes
    if type(extra_prefetch_bytes) is not int or not 0 <= extra_prefetch_bytes <= slot_bytes:
        raise CpsatError('invalid prefix bytes')
    memory = fixed + slots * slot_bytes + extra_prefetch_bytes
    if memory > STRICT and not allow_above_strict:
        raise CpsatError('sampled strict headroom exceeded; freeing memory requires proof')
    jobs = []
    # Prefix staging is conditional on a free extra buffer. A second lease
    # holds the prefix until the remainder has completed in the ring slot.
    prefix_ticks = round(pi * extra_prefetch_bytes / slot_bytes)
    for i in range(10):
        dep = ()
        if extra_prefetch_bytes:
            jobs.append(ChoiceTask(f'prefix{i}', (ResourceChoice('fast', max(1,prefix_ticks), ('PI',)),)))
            dep = (f'prefix{i}',)
        rest = max(1, pi-prefix_ticks)
        opts = (ResourceChoice('ctrl', round(rest / FAST_RATIO), ('PI',)),)
        if fast:
            opts += (ResourceChoice('fast', rest, ('PI',)),)
        jobs.append(ChoiceTask(f'load{i}', opts, dep))
    prev = None
    last = {}
    for group in range(5):
        for loop in range(2):
            for layer in range(2):
                index = 2*group + layer
                p = f'g{group}r{loop}l{layer}'
                deps = (f'load{index}',) + ((prev,) if prev else ())
                jobs.extend((ChoiceTask(p+'_pre', (ResourceChoice('cpu', before, ('CPU',)),), deps),
                             ChoiceTask(p+'_sp', (ResourceChoice('sp', sp, ('CPU', 'SP_DMA')),), (p+'_pre',)),
                             ChoiceTask(p+'_rsp', (ResourceChoice('rsp', rsp, ('CPU', 'RSP')),), (p+'_sp',)),
                             ChoiceTask(p+'_post', (ResourceChoice('cpu', after, ('CPU',)),), (p+'_rsp',))))
                prev = p+'_post'
                last[index] = prev
    leases = [BufferLease(f'load{i}', last[i], slot_bytes) for i in range(10)]
    if extra_prefetch_bytes:
        leases += [BufferLease(f'prefix{i}', f'load{i}', extra_prefetch_bytes) for i in range(10)]
    rows = solve_resource_choices(jobs, leases, memory_limit=memory, fixed_bytes=fixed,
                                  top=top, time_limit_s=time_limit_s, workers=workers,
                                  lease_groups=(tuple(range(10,20)),) if extra_prefetch_bytes else ())
    for row in rows:
        row['resource_scope'] = 'conditional coarse one-token; SP/RSP split assumed 50/50'
        row['sampled_fixed_bytes'] = fixed
        row['sampled_slot_bytes'] = slot_bytes
        row['extra_prefetch_bytes'] = extra_prefetch_bytes
    return rows

def rank_lean_schedules(*, top=3, time_limit_s=10, workers=4):
    """Price the conditional CP-SAT candidates with the lean ring simulator.

    CP-SAT solves a single token, but `scenario_ms` is a *steady* ring
    counterfactual; consequently solver order is not a proof of steady-state
    ranking. Mode switches have zero cost and the contention coefficient is
    transferred from v13. Intervals are structural scenarios, not bounds/CI.
    """
    from .lean_runtime import LEAN_MS, calibrate, fast_scenario
    c = calibrate()
    vals = [v['predicted_2slot_ms'] for v in c['variants']]
    spread = max(vals) - min(vals)
    result = []
    for row in search_lean(top=top, time_limit_s=time_limit_s, workers=workers):
        fast = [i for i in range(10) if row['spans'][f'load{i}']['choice'] == 'fast']
        estimate = fast_scenario(fast)
        saving = LEAN_MS - estimate
        result.append({'fast_loads': fast, 'scenario_ms': estimate, 'saving_ms': saving,
                       'saving_sensitivity_ms': [saving-spread, saving+spread],
                       'search_makespan_ms': row['makespan_ticks']/1000,
                       'search_bound_ms': row['bound_ticks']/1000,
                       'search_optimal': row['optimal'], 'busy_ticks': row['busy_ticks'],
                       'evidence': 'EXTRAPOLATED',
                       'caveat': 'Assumed v13-to-lean contention transfer; zero switching cost; structural sensitivity is not CI or bound; single-token CP order is not steady-state optimality.'})
    return sorted(result, key=lambda r: r['scenario_ms'])

def search_lean_chunk_overlap(stage, *, time_limit_s=10, workers=4):
    """CP-SAT chunk-pipeline ceiling for one of three measured stage walls.

    Each chunk's producer must finish before its CPU consumer, and chunk order
    is preserved separately for producer and consumer. For attention, each
    key head precedes its own softmax and that softmax precedes its value
    head; key and value jobs share one RSP. Unlike a real unmodified backend,
    CPU may work while RSP is busy. This is an opt-in implementation-change
    scenario, NOT the semantics of the current monolithic synchronous calls.
    Physical stage walls are substituted for service; contention, extra RSP
    dispatch, partial outputs and bit-exactness are not priced. Returned
    savings are optimistic what-ifs, not validated predictions.
    """
    from .lean_runtime import LEAN_MS
    choices = {'softmax': (42.244, 126.750, 36.491),
               'activation': (179.771 + 163.365, 74.333, 0.0),
               'epilogue': (444.453, 29.381, 0.0)}
    if stage not in choices:
        raise CpsatError('unknown movable stage')
    producer, cpu, value = choices[stage]
    # Twenty visits/token, eight chunks/visit; microsecond integer ticks.
    n = 8
    q = lambda ms: max(1, round(ms * 1000 / (20*n)))
    p, c = q(producer), q(cpu)
    v = q(value) if value else 0

    def solve(pipeline):
        jobs = []
        for i in range(n):
            pdeps = (f'p{i-1}',) if i else ()
            jobs.append(ChoiceTask(f'p{i}', (ResourceChoice('rsp', p, ('RSP',)),), pdeps))
            deps = (f'p{i}',) + ((f'c{i-1}',) if i else ())
            if not pipeline:
                deps += (f'p{n-1}',) if i != n-1 else ()
            jobs.append(ChoiceTask(f'c{i}', (ResourceChoice('cpu', c, ('CPU',)),), deps))
            if v:
                deps = (f'c{i}',) + ((f'v{i-1}',) if i else ())
                if not pipeline and i != n-1:
                    deps += (f'c{n-1}',)
                jobs.append(ChoiceTask(f'v{i}', (ResourceChoice('rsp', v, ('RSP',)),), deps))
        return solve_resource_choices(jobs, memory_limit=0, top=1,
                                      time_limit_s=time_limit_s, workers=workers)[0]
    base, moved = solve(False), solve(True)
    saving = max(0.0, (base['makespan_ticks'] - moved['makespan_ticks']) * 20 / 1000)
    return {'stage': stage, 'baseline_chunk_ms': base['makespan_ticks']/1000,
            'pipeline_chunk_ms': moved['makespan_ticks']/1000,
            'optimistic_saving_ms': saving, 'optimistic_point_ms': LEAN_MS-saving,
            'sensitivity_saving_ms': [0.0, saving],
            'chunk_count': n, 'optimal': base['optimal'] and moved['optimal'],
            'pipeline_busy_ticks': moved['busy_ticks'],
            'evidence': 'EXTRAPOLATED',
            'caveat': 'Hypothetical chunk-ready producer outputs; measured stage walls treated as service; zero scheduling, cache, PI contention and numerical overhead; range is optimistic scenarios, NOT a bound.'}

if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(report_hold(float(sys.argv[2]) if len(sys.argv) > 2 else 3600.0) if sys.argv[1:2] == ["hold"] else report(), indent=2))
