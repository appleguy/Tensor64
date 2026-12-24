"""Second opinion from Tick (codesign/event_sim/resource_dag.py): the plan as a graph of tasks with dependencies only, no start times.
A recorder notes, while the plan runs in tensor64-speed's replay, which finished thing each step waited for. Tick then schedules the graph by itself.
An RSP launch is cut where the CPU reads a finished row block, because Tick knows only finish-to-start dependencies. 1 tick = 1 ns."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("T64_REPO", os.path.join(HERE, "..", "..")))
from codesign.event_sim.resource_dag import Task, schedule_tasks                   # noqa: E402
import timing as T                                                                 # noqa: E402

class Recorder(T.Cart):
    def __init__(s, *a): super().__init__(*a); s.nodes = []; s.mark = 0.0; s.cpu_last = None; s.wait_on = []; s.launches = []; s.tick_at = []; s.free_at = []; s._t = 0; s._f = 0; s.moves = []
    def work(s):                                                       # CPU time since the last event becomes one CPU task
        d = s.now - s.mark; s.mark = s.now
        if d > 0 or s.wait_on: s.nodes.append(["cpu", d, ([s.cpu_last] if s.cpu_last is not None else []) + s.wait_on]); s.cpu_last = len(s.nodes) - 1; s.wait_on = []
    def until(s, t, why):
        s.work()                                                       # work before the wait must not depend on what is waited for
        if why in ("rsp", "spin_rsp"): s.wait_on.append(("rsp", len(s.launches) - 1, None)) if s.launches else None
        elif why in ("rows", "w8"): s.wait_on.append(("rsp", len(s.launches) - 1, t - s.rsp_from))
        elif why in ("load", "spin_load") and s.cur is not None: s.wait_on.append(("bus", len(s.moves) - 1))
        if t <= s.now: s.work()
        super().until(t, why); s.mark = s.now
    def launch(s, kind): super().launch(kind); s.work(); s.launches.append([s.rsp_end - s.rsp_from, s.cpu_last, set()])
    def kick(s):
        if s.tick > s._t: s.work(); s._t = s.tick; s.tick_at.append((s.tick, s.cpu_last))
        if s.freed > s._f: s.work(); s._f = s.freed; s.free_at.append((s.freed, s.cpu_last))
        super().kick()
    def start(s, at):
        k = len(s.bus); super().start(at)
        if len(s.bus) > k: s.moves.append((s.bus[-1][3], s.q[0][2], s.q[0][3]))

def tasks(plan):
    m = T.machine(Recorder, len(plan.tokens)); m.split = {i: l.lengths for i, l in enumerate(plan.loads)}; T.speed.replay(*plan.ops(), m); m.work(); ns = lambda ms: max(0, round(ms * 1e6)); out = []
    for d in m.nodes:
        for w in d[2]:
            if isinstance(w, tuple) and w[0] == "rsp" and w[2] is not None: m.launches[w[1]][2].add(ns(w[2]))
    name = lambda i, at: f"r{i}.{at}"
    for i, (d, by, cuts) in enumerate(m.launches):
        full = ns(d); at = sorted({c for c in cuts if c < full} | {full}); last = 0; prev = [f"r{i-1}.end"] if i else []
        for c in at: out.append(Task(name(i, "end" if c == full else c), c - last, ("rsp",), tuple(prev + ([f"c{by}"] if by is not None and not last else [])))); prev = [out[-1].name]; last = c
    for i, (_, d, dep) in enumerate(m.nodes):
        q = []
        for w in dep:
            if isinstance(w, int): q.append(f"c{w}")
            elif w[0] == "bus": q.append(f"b{w[1]}")
            else: full = ns(m.launches[w[1]][0]); c = None if w[2] is None else ns(w[2]); q.append(name(w[1], "end" if c is None or c >= full else c))
        out.append(Task(f"c{i}", ns(d), ("cpu",), tuple(dict.fromkeys(q))))
    first = lambda ev, v: next((f"c{c}" for x, c in ev if x >= v and c is not None), None) if v else None
    for i, (n, free, tick) in enumerate(m.moves):
        q = [x for x in ([f"g{i-1}"] if i else []) + [first(m.free_at, free), first(m.tick_at, tick)] if x]
        out.append(Task(f"b{i}", ns(n / (m.mbs * 1000) + m.per / 1000), ("cart",), tuple(q))); out.append(Task(f"g{i}", ns(m.gap / 1000), ("cart",), (f"b{i}",)))
    return m, out

def run(plan, t=2):
    """(replay period, Tick period, number of tasks) of settled token t. Tasks from the token's first launch to the next token's first launch; what
    happened before enters as ready times taken from the replay, so an error can only come from inside the token. Tick's scheduler is quadratic."""
    m, ts = tasks(plan); L = len(m.launches) // len(plan.tokens); done = {}
    order = {x.name: x for x in ts}
    def fin(n):
        todo = [n]
        while todo:
            y = todo[-1]
            if y in done: todo.pop(); continue
            miss = [q for q in order[y].depends_on if q not in done]
            if miss: todo += miss; continue
            done[y] = max((done[q] for q in order[y].depends_on), default=0) + order[y].ticks; todo.pop()
        return done[n]
    for n in order: fin(n)
    a, b = done[f"r{L * t - 1}.end"], done[f"r{L * (t + 1) - 1}.end"]; cut = [x for x in ts if a < done[x.name] <= b + 2000000]; inside = {x.name for x in cut}
    sub = [Task(x.name, x.ticks, x.resources, tuple(q for q in x.depends_on if q in inside), max([0] + [done[q] - a for q in x.depends_on if q not in inside])) for x in cut]
    s = {x.name: x for x in schedule_tasks(sub, dict(cpu=1, rsp=1, cart=1)).spans}
    return m.rsp[L * (t + 1) - 1][1] - m.rsp[L * t - 1][1], s[f"r{L * (t + 1) - 1}.end"].end / 1e6, len(sub), max(abs(s[n].end - (done[n] - a)) for n in inside) / 1e6
