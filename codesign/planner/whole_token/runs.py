"""runs.py: which part of each run of blocks lives in the cartridge, and at which address. A run is a list of blocks read one after the other when it is needed (one expert, one adapter, one table).
Of each run a prefix may stay in the cartridge (at least `least` blocks, in steps of `step`, `prefix` at most), and some later blocks may stay by themselves (`alone`); the rest is read from the card at every use.
Worth of a choice = uses a token x card time it saves x weight of the run's stage. Card time of the missing part: every stretch costs one start, every skip one jump, the bytes at the card's rate.
solve(runs, sizes, windows, card, weight, align, guard, seconds) -> {run: (blocks in the prefix, prefix address, {alone block: address})}, card us saved a token, upper bound. Exact in the number of objects of each size per window (CP-SAT). No model names or sizes in here.
t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
import itertools
from collections import defaultdict
from ortools.sat.python import cp_model


def missing(run, sizes, card, n, kept):
    """card time a use when the first n blocks and the blocks in `kept` are at home"""
    t = 0.; k = n; N = len(run['blocks'])
    while k < N:
        if k in kept: k += 1; continue
        e = k
        while e < N and e not in kept: e += 1
        t += card['fixed_us'] + card['jump_us'] + sum(sizes[b] for b in run['blocks'][k:e]) / card['rate_MBps']; k = e
    return t


def options(run, sizes, card):
    """(prefix blocks, alone blocks kept, card us saved a use, object sizes)"""
    whole = missing(run, sizes, card, 0, ()); out = []
    for n in range(run['least'], run['prefix'] + 1, run['step']):
        for r in range(len(run['alone']) + 1):
            for kept in itertools.combinations(run['alone'], r):
                out.append((n, kept, whole - missing(run, sizes, card, n, kept), [sum(sizes[b] for b in run['blocks'][:n])] * (n > 0) + [sizes[run['blocks'][k]] for k in kept]))
    return out


def solve(runs, sizes, windows, card, weight=None, align=512, guard=4, seconds=30, workers=8):
    up = lambda z: -(-z // align) * align; m = cp_model.CpModel(); W = sorted(windows); pick = {}; made = defaultdict(list); value = []
    for r in runs:
        O = options(r, sizes, card); v = [m.new_bool_var('') for _ in O]; m.add_exactly_one(v); pick[r['name']] = (r, O, v)
        for (n, kept, us, objs), x in zip(O, v):
            value.append(round(us * r['uses'] * (weight or {}).get(r['stage'], 1.) * 16) * x)
            for z in set(objs): made[z].append(objs.count(z) * x)
    slack = min(up(z + 2 * guard) - z - 2 * guard for z in made)                    # the last object of a window needs no alignment room behind it
    count = {(z, w): m.new_int_var(0, (b - a) // z, '') for z in made for w, (a, b) in enumerate(W) if b - a >= z}
    for z in made: m.add(sum(count[z, w] for w in range(len(W)) if (z, w) in count) == sum(made[z]))
    for w, (a, b) in enumerate(W):
        first = up(a + guard) - guard; c = [up(z + 2 * guard) * count[z, w] for z in made if (z, w) in count]
        if c: m.add(sum(c) <= max(0, b - first + slack))
    m.maximize(sum(value)); s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = seconds; s.parameters.num_workers = workers; st = s.solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE): raise RuntimeError('no homes: ' + s.status_name(st))
    at = defaultdict(list)
    for w, (a, b) in enumerate(W):
        x = up(a + guard)
        for z in sorted((z for z in made if (z, w) in count), reverse=True):
            for _ in range(s.value(count[z, w])):
                if x + z + guard > b: raise RuntimeError('address outside its window')
                at[z].append(x); x = up(x + z + 2 * guard)
    out = {}
    for name, (r, O, v) in pick.items():
        n, kept, _, objs = next(o for o, x in zip(O, v) if s.value(x)); objs = list(objs); p = at[objs.pop(0)].pop() if n else None
        out[name] = (n, p, {k: at[z].pop() for k, z in zip(kept, objs)})
    assert not any(at.values()); return out, s.objective_value / 16, s.best_objective_bound / 16
