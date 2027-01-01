"""Addresses for lifetimes that repeat every period: CP-SAT, two-dimensional no-overlap (time x address), 16-byte address unit.
    python place.py problems.json answers.json [seconds] [workers]
problem: dict(period, pool, slot, items=[dict(name, expert, bytes, pieces=[[offset, bytes, begin, end], ...])]) with times in ms, begin may be before 0.
Only the order of begins and ends matters, so times become ranks: nothing is rounded, and memory released and taken at one instant may be shared.
An expert sits in a whole slot; a matrix anywhere, its pieces one behind the other. A lifetime that crosses the end of the period is cut in two
with one address, so the answer is the same for every token."""
import json, math, sys, time
from ortools.sat.python import cp_model
U = 16

def solve(pb, seconds=None, workers=8, log=False, hint=None):
    m = cp_model.CpModel(); P = pb["period"]; pool = pb["pool"] // U; slot = pb["slot"] // U; X, Y = [], []; addr = []; rows = []; grid = {0.0, round(P, 7)}
    for i, it in enumerate(pb["items"]):
        n = (it["bytes"] + 16 + U - 1) // U                           # 16 bytes of guard behind every object, as in the decoder
        if it["expert"]: s = m.new_int_var(0, pb["pool"] // pb["slot"] - 1, ""); base = slot * s
        else: s = m.new_int_var(0, pool - n, ""); base = s
        addr.append((s, it["expert"]))
        for off, size, b, e in it["pieces"]:
            assert 0 < e - b <= P + 1e-6, (it["name"], b, e, P); k = math.floor(b / P + 1e-9); b = max(0.0, round(b - k * P, 7)); e = round(e - k * P, 7)
            lo = -(-off // U); hi = n if off + size == it["bytes"] else -(-(off + size) // U)      # a cut inside a unit gives the unit to the earlier piece, which is there longer
            if it["expert"]: lo, hi = 0, slot
            y = m.new_fixed_size_interval_var(base + lo, hi - lo, "")
            for u, v in ([(b, e)] if e <= P + 1e-6 else [(b, P), (0.0, e - P)]):
                u, v = round(u, 7), min(round(v, 7), round(P, 7)); grid |= {u, v}
                if v > u: rows.append((u, v, y))
    rank = {}; last = None
    for x in sorted(grid):
        if last is None or x - last > 1e-6: k = len(set(rank.values()))
        rank[x] = k; last = x
    for u, v, y in rows:
        if rank[v] > rank[u]: X.append(m.new_fixed_size_interval_var(rank[u], rank[v] - rank[u], "")); Y.append(y)
    m.add_no_overlap_2d(X, Y); m.add_cumulative(X, [y.size_expr() for y in Y], pool)      # the second is implied; it helps propagation
    if hint:
        for (s, _), h in zip(addr, hint): m.add_hint(s, h)
    cp = cp_model.CpSolver(); cp.parameters.max_time_in_seconds = float("inf") if seconds is None else seconds; cp.parameters.num_workers = workers; cp.parameters.log_search_progress = log
    t = time.time(); name = cp.status_name(cp.solve(m)); ans = dict(status=name, seconds=time.time() - t)
    if name in ("OPTIMAL", "FEASIBLE"): ans["addr"] = [cp.value(s) * (pb["slot"] if ex else U) for s, ex in addr]
    return ans

if __name__ == "__main__":
    pbs = json.load(open(sys.argv[1])); out = []
    for pb in pbs:
        a = solve(pb, float(sys.argv[3]) if len(sys.argv) > 3 else None, int(sys.argv[4]) if len(sys.argv) > 4 else 8); out.append(a); print(pb.get("name", ""), "%.2f" % pb["period"], a["status"], "%.1f s" % a["seconds"], flush=True)
        json.dump(out, open(sys.argv[2], "w"))
