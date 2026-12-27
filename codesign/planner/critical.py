"""The critical path of a replay: from the last task back through whatever finished last, over tick.py's dependency graph. Gives the ms that each unit
contributes to the path. It is a statement about today's timing only: speed up the path and another one takes over, so what_if.py measures gains."""
import collections, sys
import timing as T, tick

class AsBuilt:                                                         # the current build's own trace, in the form tick.tasks expects
    tokens = [None]; loads = []
    def ops(p): return T.program()

def path(plan):
    m, ts = tick.tasks(plan)
    by, done = tick.analyze_dependencies(ts, tick.CAPACITIES)
    out = []; n = max(done, key=done.get); total = done[n] / 1e6; kinds = [r[2] for r in m.rsp]
    while n:
        x = by[n]; out.append((n, x.ticks / 1e6)); n = max(x.depends_on, key=done.get) if x.depends_on else None
    use = collections.Counter()
    for n, d in out: use["cpu" if n[0] == "c" else "card" if n[0] in "bg" else "rsp " + T.speed.NAMES[kinds[int(n[1:].split(".")[0])]]] += d
    return total, use, out[::-1], m

if __name__ == "__main__":
    total, use, _, m = path(AsBuilt()); print("replay %.2f ms, graph %.2f ms" % (m.now, total)); print({k: round(v, 1) for k, v in use.most_common()})
