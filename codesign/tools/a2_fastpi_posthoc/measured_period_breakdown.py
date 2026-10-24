#!/usr/bin/env python3
"""Per-period decomposition of x5v6 traces (scratch, t64-codesign 2026-10-23). Read-only on captures.
Usage: period_breakdown.py CAPTURE_DIR CASE   -> per TOKEN_BEG period (j -> j+1): wall, PI busy (clipped), fence, RSP wait."""
import csv, sys
from pathlib import Path

TPS = 46_875_000
ms = lambda t: t * 1000.0 / TPS


def load(p):
    return [(int(r["t_ticks"]), r["type"], r["arg"], r["detail"]) for r in csv.DictReader(open(p, newline=""))]


def pair(rows, beg, end, keyed=False):
    out, open_ = [], {}
    for t, ty, arg, _ in rows:
        k = arg if keyed else 0
        if ty == beg:
            open_[k] = t
        elif ty == end and k in open_:
            out.append((open_.pop(k), t))
    return out


def clip(iv, a, b):
    return sum(max(0, min(y, b) - max(x, a)) for x, y in iv)


def main():
    cap, case = Path(sys.argv[1]), sys.argv[2]
    rows = load(cap / "trace" / f"{case}.csv")
    b = [t for t, ty, *_ in rows if ty == "TOKEN_BEG"]
    pi = pair(rows, "PI_ISSUE", "PI_COMPLETE")
    fence = pair(rows, "FENCE_BEG", "FENCE_END", keyed=True)
    rsp = pair(rows, "RSP_WAIT_BEG", "RSP_WAIT_END")
    isr = pair(rows, "ISR_ENTER", "ISR_EXIT")
    res = []
    for j in range(len(b) - 1):
        a, e = b[j], b[j + 1]
        res.append(dict(period=f"{j}->{j+1}", wall=ms(e - a), pi_busy=ms(clip(pi, a, e)), fence=ms(clip(fence, a, e)),
                        rsp_wait=ms(clip(rsp, a, e)), isr=ms(clip(isr, a, e))))
    for r in res:
        r["pi_idle"] = r["wall"] - r["pi_busy"]
        print(cap.name[-12:], case, " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    mid = res[1:3]
    print("  mean(1->2,2->3):", {k: round(sum(r[k] for r in mid) / 2, 3) for k in mid[0] if k != "period"})


main()
