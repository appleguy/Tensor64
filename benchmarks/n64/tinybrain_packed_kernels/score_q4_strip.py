"""Decode QS diagnostic and lean Ares rows. No estimate of physical latency."""
import json
import sys
from collections import defaultdict
from statistics import mean

ORDER = [0, 1, 2, 2, 1, 0, 1, 2, 0, 0, 2, 1]
ARMS = ("stock", "delayed", "signals")


def check(ok, name):
    if not ok:
        raise ValueError(name)


def diagnostic(slabs, arm, events, summary, wall):
    # Event times are relative to the corresponding W.lo. A launch interval
    # includes CPU work and is never added to the component ledger.
    n = slabs*8
    kinds = defaultdict(list)
    dma = []
    intervals = []
    end = wall["project"]
    for kind, idx, size, lo, poll, hi, ready in events:
        check(kind in ("h", "f", "s", "i", "o") and ready in (0, 1), "event")
        check(0 <= lo <= poll <= hi <= end, "event outside projection")
        if kind in ("i", "o"):
            dma.append((kind, idx, size))
        else:
            check(not size and idx == len(kinds[kind]), "event order")
        kinds[kind].append((lo, poll, hi, ready))
        intervals.append((poll if kind == "h" else lo, hi, kind))
    h, s, f, o = (kinds[k] for k in "hsfo")
    expected = [("i", 4096, 832 if arm else 512), ("i", 4000, 16)]
    if arm == 0:
        expected += ([("i", 0, 528)] + [("i", 1600, 1152), ("o", 3584, 64)]*8)*slabs
    check(dma == expected, "CPU-issued DMA plan")
    check((len(h), len(s), len(f)) == (1 if arm else n, 8 if arm == 2 else 0, n),
          "incomplete launch/release/fold trace")
    check(summary == dict(slabs=slabs, arm=arm, events=len(events), starts=len(h),
          signals=len(s), folds=n, cpu_dma=len(dma), bytes=sum(d[2] for d in dma), bad=0),
          "diagnostic totals")
    if arm == 0:
        for i in range(n):
            check(h[i][2] <= o[i][0] <= o[i][2] <= f[i][0], "stock DMA fence")
            if i+1 < n:
                check(o[i][2] <= h[i+1][0] <= f[i][0] and f[i][2] <= h[i+1][1],
                      "previous fold outside next launch-to-poll")
    elif arm == 1:
        check(h[0][2] <= f[0][0], "early delayed fold")
    else:
        for g in range(8):
            start = g*slabs-1 if g else 0
            stop = (g+1)*slabs-1
            check(h[0][0] <= s[g][0] and s[g][2] <= f[start][0] and
                  f[stop-1][2] <= (s[g+1][0] if g < 7 else h[0][1]), "signal fence")
        check(h[0][2] <= f[-1][0], "early terminal fold")
    parts = {}
    last = 0
    for lo, hi, k in sorted(intervals):
        check(lo >= last, "CPU bracket overlap")
        last = hi
        parts[k] = parts.get(k, 0)+hi-lo
    parts["unattributed"] = end-sum(parts.values())
    return dict(wall=wall, disjoint=parts, final_fold=f[-1][2]-f[-1][0],
                after_last_release_to_join=end-(h[-1][2] if arm else o[-1][2]),
                halt_ready_first=sum(e[3] for e in h), sig_ready_first=sum(e[3] for e in s),
                dma_ready_first=sum(e[3] for k in "io" for e in kinds[k]),
                cpu_dma_poll=sum(e[2]-e[1] for k in "io" for e in kinds[k]),
                launch_to_observed_halt_inclusive=sum(e[2]-e[0] for e in h),
                events=events)


def score(lines):
    audit, keys, ends = [], [], []
    events, summaries, lean, diag = defaultdict(list), {}, defaultdict(list), {}
    for line in lines:
        if not line.startswith("QS,"):
            continue
        _, name, *data = line.strip().split(",")
        if name == "E":
            a, b, kind, *v = data
            events[int(a), int(b)].append([kind, *map(int, v)])
            continue
        check(name in ("END", "W", "D", "A"), "unknown or failed row")
        d = {k: int(v) for k, v in (x.split("=") for x in data)}
        check(d["bad"] == 0, "guest check failure")
        if name == "END":
            ends.append(d)
            continue
        key = slabs, arm = d["slabs"], d["arm"]
        if name == "A":
            check(d["tiles"] == 8*slabs and not d["raw_bad"], "raw audit")
            audit.append((slabs, d["test"], arm))
        elif name == "D":
            check(key not in summaries, "duplicate diagnostic")
            summaries[key] = d
        else:
            warm, instr = d["warm"], d["diag"]
            check(d["drain"] == int(warm or instr), "drain")
            d["project"] = (d["joined"]-d["lo"]) % 2**32
            d["outer"] = (d["hi"]-d["lo"]) % 2**32
            check(0 < d["project"] <= d["outer"] < 2**31, "clock")
            keys.append((slabs, arm, d["rep"], instr, warm))
            if instr:
                diag[key] = diagnostic(slabs, arm, events[key], summaries[key], d)
            else:
                lean[slabs, arm, warm].append(d)
    check(ends == [dict(checks=78, integer=7680, output=4992, bad=0)], "terminal")
    check(audit == [(a, t, b) for a in (2, 3) for t in range(4) for b in range(3)], "audit")
    order = [(a, i, 0, w) for i, a in enumerate(ORDER) for w in (0, 1)]
    order += [(a, a, 1, 0) for a in range(3)]
    check(keys == [(s, *k) for s in (2, 3) for k in order], "paired schedule")
    result = {}
    for s in (2, 3):
        shape = {}
        for a, name in enumerate(ARMS):
            row = {"diagnostic": diag[s, a], "launches": 1 if a else s*8,
                   "packet_bytes": s*8*1184, "payload_dma_bytes": s*(528+8*(1152+64)),
                   "payload_dma_commands": s+8*s+(9 if a else 8*s),
                   "cold_extra_dma_bytes": (832 if a else 512)+16}
            for w in (0, 1):
                arms = lean[s, a, w]
                delta = [x["project"]-y["project"] for x, y in zip(arms, lean[s, 0, w])]
                row["warm" if w else "cold"] = dict(
                    project_mean=mean(z["project"] for z in arms), minus_stock=delta,
                    drain_inclusive_mean=mean(z["outer"] for z in arms) if w else None,
                    rows=arms)
            shape[name] = row
        result[str(s*256)] = shape
    return dict(source="Ares only", nominal_count_hz=46875000, check=ends[0],
                event_fields="kind,index,bytes,start,first_poll,observed_end,ready_first",
                disjoint="i/o CPU DMA incl polls, s/h signal/halt polls, f ordered fold",
                shapes=result)


if __name__ == "__main__":
    print(json.dumps(score(sys.stdin), separators=(",", ":")))
