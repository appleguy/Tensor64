"""Layout-test scorer (t64-codesign 2026-10-24): per-stage CPU time per token (ISR time removed, tokens 1-3 of a case) for the
fast ROM (a2f), the control ROM (a2c) and the fast ROM binary-patched to control DOM1 (5,5,15,1) with identical code layout (a2p).
If the fast-minus-control gap follows the layout, fast-minus-a2p stays near the fast-minus-control gap; if it follows PI timing
(contention or DOM1 timing), fast-minus-a2p shrinks toward zero. MEAS-PHYS only. No Tick input, no refit.
Usage: python3 layout_arm_compare.py CASE INDEX.jsonl [INDEX.jsonl ...]   (label prefixes a2f, a2c, a2p; later index lines win)"""
import csv, json, sys
from bisect import bisect_right
from pathlib import Path
from statistics import mean

T = 46_875  # Count ticks per ms
NAMES = {0: "EMBED", 1: "NORM", 2: "QUANT", 3: "GEMV", 4: "EPI", 5: "ROPE", 6: "KVSTORE", 7: "AQUANT", 8: "AKEY", 9: "ASOFT",
         10: "AVAL", 11: "AFIN", 12: "ACT", 13: "HEAD"}  # e2e_core.h stage enum


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def overlap(merged, starts, a, b):
    i = max(0, bisect_right(starts, a) - 1)
    tot = 0
    while i < len(merged) and merged[i][0] < b:
        tot += max(0, min(merged[i][1], b) - max(merged[i][0], a))
        i += 1
    return tot


def per_token(cap, case):
    """{stage: (ms_per_token_net_of_isr, instances_per_token, pi_fraction_mean)} over tokens 1..3 (two tokens)."""
    rows = [(int(r["t_ticks"]), r["type"], int(r["arg"])) for r in csv.DictReader(open(Path(cap) / "trace" / f"{case}.csv"))]
    beg = [t for t, ty, _ in rows if ty == "TOKEN_BEG"]
    lo, hi = beg[1], beg[3]
    pi, cur, isr, ci = [], None, [], None
    for t, ty, a in rows:
        if ty == "PI_ISSUE":
            cur = t
        elif ty == "PI_COMPLETE" and cur is not None:
            pi.append((cur, t)); cur = None
        elif ty == "ISR_ENTER":
            ci = t
        elif ty == "ISR_EXIT" and ci is not None:
            isr.append((ci, t)); ci = None
    im, pm = merge(isr), merge(pi)
    is_, ps = [x[0] for x in im], [x[0] for x in pm]
    tot, cnt, frac, open_ = {}, {}, {}, {}
    for t, ty, a in rows:
        if not lo <= t < hi:
            continue
        if ty == "STAGE_BEG":
            open_[a] = t
        elif ty == "STAGE_END" and a in open_:
            t0 = open_.pop(a)
            d = t - t0
            if d <= 0:
                continue
            tot[a] = tot.get(a, 0) + (d - overlap(im, is_, t0, t))
            cnt[a] = cnt.get(a, 0) + 1
            frac.setdefault(a, []).append(overlap(pm, ps, t0, t) / d)
    return {a: (tot[a] / T / 2, cnt[a] / 2, mean(frac[a])) for a in tot}


def main():
    case = sys.argv[1]
    caps = {"a2f": {}, "a2c": {}, "a2p": {}}
    for idx in sys.argv[2:]:
        for line in Path(idx).read_text().splitlines():
            j = json.loads(line)
            if j["label"][:3] in caps and j.get("strict_passed"):
                caps[j["label"][:3]][j["label"]] = j["capture"]
    res = {k: {lab: per_token(c, case) for lab, c in v.items()} for k, v in caps.items()}
    print(f"{case}: ms per token by stage (tokens 1-3, ISR time removed); arms: " +
          ", ".join(f"{k}={sorted(v)}" for k, v in res.items()))
    print("stage      inst/tok | fast ms | ctrl ms | patched ms | fast-ctrl | fast-patched | patched-ctrl | per-round fast-patched (min..max)")
    sums = {"fc": 0.0, "fp": 0.0, "pc": 0.0}
    for st in sorted({s for arm in res.values() for r in arm.values() for s in r}):
        def m(arm):
            v = [r[st][0] for r in res[arm].values() if st in r]
            return mean(v) if v else float("nan")
        f, c, p = m("a2f"), m("a2c"), m("a2p")
        n = mean([r[st][1] for arm in res.values() for r in arm.values() if st in r])
        rounds = [fr[st][0] - mean(pr[st][0] for pr in res["a2p"].values() if st in pr)
                  for fr in res["a2f"].values() if st in fr and any(st in pr for pr in res["a2p"].values())]
        rng = f"{min(rounds):+.3f}..{max(rounds):+.3f}" if rounds else "-"
        print(f"{st:2d} {NAMES.get(st, '?'):7s} {n:7.1f} | {f:8.3f} | {c:8.3f} | {p:10.3f} | {f-c:+9.3f} | {f-p:+12.3f} | {p-c:+12.3f} | {rng}")
        if f == f and c == c and p == p:
            sums["fc"] += f - c; sums["fp"] += f - p; sums["pc"] += p - c
    print(f"sum of the stages above: fast-ctrl {sums['fc']:+.3f} ms/token, fast-patched {sums['fp']:+.3f}, patched-ctrl {sums['pc']:+.3f}")


if __name__ == "__main__":
    main()
