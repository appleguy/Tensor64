"""One token as a dependency graph of RSP launches and CPU work, with the least time that must pass between any two moments that matter to the cart.

Edges (all from the decoder's own order of work, timing.skeleton): CPU work in sequence; a launch starts after the CPU reaches it and after the RSP's
previous launch; the CPU may read a row block as soon as it is finished; the CPU waits where the program waits. Loads are not here: they are what the
solver decides. Relaxed on purpose, so that a longest path is a lower bound: expert pairs follow each other without waiting for the CPU to poll, and the
CPU time of starting them is not charged to the CPU's own work.

Events: for every object that comes from the card, D = start of the first RSP launch that reads it, C = end of the last one; for the experts, D and C of
each of the 240 pairs. One RSP, so all events are in one order."""
import numpy as np
import timing as T
R = T.speed

def evaluate(tokens=1, dur=None, cpu=None, setup=None):
    """Returns (events, at, sep): events = [(token, kind, index)], kind in D/C + dense/adapter/pair; at[e] = earliest time with loads for free;
    sep[e, f] = longest path from e to f (-inf if none). dur: optional replacement of the kernel durations."""
    sk, st = T.skeleton(); c = T.calibration(); dur = dur or c["dur"]; blk = c["blk"]; f = cpu or c["cpu"]; st = (setup if setup is not None else st) * f
    ne = tokens * 2 * (18 + 10 + 240); V = lambda: np.full(ne + 1, -np.inf); names = []; at = np.zeros((ne, ne + 1))
    cp = V(); cp[ne] = 0.0; end = cp.copy(); frm = cp.copy()              # last entry: the path from the token's start
    def event(vec, name): i = len(names); names.append(name); vec = vec.copy(); at[i] = vec; vec[i] = 0.0; return vec
    for t in range(tokens):
        n = [0] * 5; kind = None; blocks = 1; d = 0; want = []; open_ = None; chain = None; w8 = 0.0
        for o in sk:
            k = o[0]
            if k == "work": cp = cp + o[1] * f
            elif k == "sync": cp = np.maximum(cp, end)
            elif k in ("row", "w8sum"):
                if kind == (R.ROWS if k == "row" else R.W8): cp = np.maximum(cp, frm + d * min(1, (o[1] + 1) / blocks))
            elif k in ("dense", "adapter"): want = want + [o]
            elif k == "launch":
                q = o[1]; j = n[q]; n[q] += 1; s = np.maximum(cp, end) if chain is None else cp
                shut = []                                             # objects whose last reader is this launch; the head's two loads share one launch
                for w in want:
                    if w[0] == "dense": s = event(s, (t, "D", "dense", w[1])); shut.append(w)
                    elif open_ is None: s = event(s, (t, "D", "adapter", w[1])); open_ = w
                    else: open_ = None; shut.append(w)
                cp = s; frm = s; kind = q; d = dur[q][j]; blocks = max(1, blk[q][j]); e = s + d
                if chain is not None: w8 += d
                for w in shut: e = event(e, (t, "C", w[0], w[1]))
                want = []; end = e
            elif k == "pairs":
                s = np.maximum(cp, end) + st; cp = s; begin = s; chain = []; w8 = 0.0; base = n[R.PAIR]
                for i in range(16):
                    s = event(s if not i else chain[-1] + st, (t, "D", "pair", 16 * o[1] + i)); chain.append(event(s + dur[R.PAIR][base + i], (t, "C", "pair", 16 * o[1] + i)))
                n[R.PAIR] += 16; total = sum(dur[R.PAIR][base:base + 16]) + 15 * st; kind = R.PAIR; end = chain[0]    # a wait inside the chain is for the pair that runs, at least the first
            elif k == "pairwait": cp = np.maximum(cp, chain[0])
            elif k == "spin": cp = np.maximum(np.maximum(cp, chain[-1]), begin + total + w8); end = cp; chain = None
            elif k == "read": cp = cp + o[1] / (c["mbs"] * 1000) + c["per"] / 1000
        last = np.maximum(cp, end)
    assert len(names) == ne, (len(names), ne)
    return names, at[:, ne].copy(), at[:, :ne].T.copy(), last[ne]
