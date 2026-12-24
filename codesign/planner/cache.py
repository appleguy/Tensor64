"""The least cart time that any keep/fetch policy can reach, with the future known.

Every object on the card has a list of uses. Between two uses it either stays in RDRAM (and takes its bytes over that whole gap) or is fetched again
(and takes its cart time). Minimise cart time under a byte limit at every point: a linear program with one 0..1 variable per gap. The matrix has the
consecutive-ones property, so for equal sizes (experts only) the LP optimum is integral (min-cost flow; Belady's rule is the same thing for equal
costs). With mixed sizes the LP is a lower bound and rounding costs at most a few objects.
What the bound leaves out: fragmentation, and the memory that a load needs while it arrives early. Both can only make the truth worse."""
from ortools.linear_solver import pywraplp

def windows(shape, tokens, cyclic):
    """steps of a run of tokens; cyclic: the run repeats for ever."""
    seq = []
    for t, visits in enumerate(tokens): seq += [(t, n, a, b) for n, a, b in shape.steps(visits)]
    uses = {}
    for i, (_, _, a, b) in enumerate(seq):
        for o in a + b: uses.setdefault(o, []).append(i)
    gaps = []                                                        # (object, from step, to step); to > len(seq) wraps
    for o, u in uses.items():
        gaps += [(o, x, y) for x, y in zip(u, u[1:])]
        if cyclic: gaps.append((o, u[-1], u[0] + len(seq)))
    return seq, uses, gaps

def solve(shape, tokens, capacity, cost, cyclic=True, resident=True, integer=False, frozen=(), limit=None, reserve=None):
    """capacity: bytes for everything that comes from the card (core matrices included when resident). cost(obj) -> ms.
    reserve[step]: bytes set aside for loads in flight (a heuristic for plans that must be executed; leave None for a bound).
    Returns dict(ms = cart time of the run, keep = kept gaps, fetches = {(object, step)})."""
    seq, uses, gaps = windows(shape, tokens, cyclic); n = len(seq); lp = pywraplp.Solver.CreateSolver("CBC" if integer else "GLOP")
    if limit: lp.SetTimeLimit(int(limit * 1000))
    size = lambda o: shape.obj[o].bytes
    fixed = 0 if resident else sum(o.bytes for o in shape.obj.values() if o.kind == "resident")
    x = {}; over = [[] for _ in range(n)]; cross = [[] for _ in range(n)]
    for g in gaps:
        o, a, b = g; kind = shape.obj[o].kind
        if not resident and kind == "resident": continue
        v = x[g] = lp.NumVar(0, 1, "") if not integer else lp.IntVar(0, 1, "")
        if g in frozen: v.SetBounds(0, 0)
        for i in range(a, b): cross[i % n].append((size(o), v))     # crosses the boundary after step i
        for i in range(a + 1, b): over[i % n].append((size(o), v))  # lies in memory during step i without being used in it
    for i, (_, name, a, b) in enumerate(seq):
        if a and name.startswith("visit"): need = 2 * size(a[-1])   # one pair at a time is the least a visit can hold
        else: need = max(size(o) for o in a)
        r = reserve[i] if reserve else 0
        lp.Add(sum(s * v for s, v in cross[i]) <= capacity - fixed - r); lp.Add(sum(s * v for s, v in over[i]) + need <= capacity - fixed - r)
    once = sum(cost(shape.obj[o]) for o in uses if shape.obj[o].kind != "resident" or resident)
    total = sum(cost(shape.obj[g[0]]) for g in x) + (0 if cyclic else once)
    lp.Maximize(sum(cost(shape.obj[g[0]]) * v for g, v in x.items())); st = lp.Solve()
    assert st in (0, 1), st
    best = lp.Objective().BestBound() if integer else lp.Objective().Value()
    keep = {g: v.solution_value() for g, v in x.items() if v.solution_value() > 1e-6}
    return dict(ms=total - lp.Objective().Value(), bound=total - best, keep=keep, seq=seq, gaps=list(x), n=n)
