#!/usr/bin/env python3
"""Summarize a T64 ares RSP profile (prof.pc.tsv): where RSP cycles go. EMULATOR label (ares pipeline model).

Cycle classes per issue slot (ares Pipeline: 1 cycle per issue + 1 per stall; a dual issue puts 2 ops in 1 cycle):
issue cycles = count; stall cycles = stalls; dual = count of slots that also issued the next op.
DMA/status poll = MFC0 of SP_STATUS/DMA_FULL/DMA_BUSY/SEMAPHORE (rd 4-7) plus the branch closing its loop.
Usage: analyze_rsp_profile.py PREFIX [--top N]   (PREFIX/prof.pc.tsv)
"""
import csv, sys, collections, argparse
ap = argparse.ArgumentParser(); ap.add_argument("prefix"); ap.add_argument("--top", type=int, default=20)
a = ap.parse_args()
rows = list(csv.DictReader(open(f"{a.prefix}/prof.pc.tsv"), delimiter="\t"))
for r in rows:
    for k in ("count", "clocks", "stalls", "dual"): r[k] = int(r[k])
    r["pc"] = int(r["pc"], 16); r["ins"] = int(r["instruction"], 16)

def cls(i):
    op = i >> 26
    if op == 0x12: return "vu" if (i >> 25) & 1 else "cop2-move"
    if op in (0x32, 0x3a): return "vload" if op == 0x32 else "vstore"
    if op == 0x10:
        rs, rd = (i >> 21) & 31, (i >> 11) & 31
        return ("mfc0-poll" if rd in (4, 5, 6, 7) else "mfc0") if rs == 0 else "mtc0"
    if op in (0x04, 0x05, 0x06, 0x07, 0x01, 0x02, 0x03) or (op == 0 and (i & 63) in (8, 9)): return "branch"
    if op in (0x20, 0x21, 0x23, 0x24, 0x25): return "load"
    if op in (0x28, 0x29, 0x2b): return "store"
    if op == 0 and (i & 63) == 13: return "break"
    return "su"

tot = collections.Counter(); bycls = collections.defaultdict(collections.Counter)
by_pc = {(r["pc"], r["ins"]): r for r in rows}
for r in rows:
    c = cls(r["ins"]); r["cls"] = c
    cyc = r["clocks"] // 3
    for k, v in (("slots", r["count"]), ("cycles", cyc), ("stall", r["stalls"]), ("dual", r["dual"])):
        tot[k] += v; bycls[c][k] += v
# poll loops: a backward branch whose target range contains an mfc0-poll at the same IMEM image is a wait loop
poll_pcs = {r["pc"] for r in rows if r["cls"] == "mfc0-poll"}
poll_cyc = sum(r["clocks"] // 3 for r in rows if r["cls"] == "mfc0-poll" or
               (r["cls"] == "branch" and any(0 < r["pc"] - p <= 8 for p in poll_pcs)))
C = tot["cycles"]
print(f"RSP busy cycles {C:,} ({C / 62.5e6 * 1e3:.3f} ms at 62.5 MHz); issue slots {tot['slots']:,}; "
      f"ops issued {tot['slots'] + tot['dual']:,}")
print(f"  single-issue slots {100 * (tot['slots'] - tot['dual']) / C:5.1f}% | dual-issue slots {100 * tot['dual'] / C:5.1f}% "
      f"| stall cycles {100 * tot['stall'] / C:5.1f}% | other (branch delay etc.) "
      f"{100 * (C - tot['slots'] - tot['stall']) / C:5.1f}%")
print(f"  status/DMA poll loops (mfc0 rd 4-7 + closing branch): {100 * poll_cyc / C:5.1f}% of cycles")
print("  VU ops per cycle: %.3f (issue ceiling 1.0)" % ((bycls['vu']['slots']) / C if C else 0))
print("class        cycles%   slots   stalls   dual")
for c, v in sorted(bycls.items(), key=lambda kv: -kv[1]["cycles"]):
    print(f"{c:12s} {100 * v['cycles'] / C:6.2f}% {v['slots']:9,} {v['stall']:8,} {v['dual']:8,}")
print(f"top {a.top} PCs by cycles (pc, instr, class, count, cycles/exec, stalls/exec, dual/exec)")
for r in sorted(rows, key=lambda r: -r["clocks"])[:a.top]:
    n = r["count"]
    print(f"  {r['pc']:03x} {r['ins']:08x} {r['cls']:9s} {n:9,} {r['clocks'] / 3 / n:5.2f} {r['stalls'] / n:5.2f} {r['dual'] / n:4.2f}")
