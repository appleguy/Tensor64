"""CPU activity inside the PI idle gap before load K (MEASURED-PHYS trace). Prints events + stage time inside the window."""
import csv, sys, collections
TPS = 46_875_000
p, K = sys.argv[1], int(sys.argv[2])
rows = [(int(r["t_ticks"]), r["engine_src"], r["type"], int(r["arg"]), r["detail"]) for r in csv.DictReader(open(p))]
iss = {a: t for t, s, ty, a, d in reversed(rows) if ty == "PI_ISSUE"}
comp = {a: t for t, s, ty, a, d in reversed(rows) if ty == "PI_COMPLETE"}
lo, hi = comp[K - 1], iss[K]
print(f"gap before k={K}: {(hi - lo) * 1000 / TPS:.3f} ms")
st = collections.defaultdict(int); open_ = {}
for t, s, ty, a, d in rows:
    if ty in ("STAGE_BEG", "SD_JOB_BEG", "ENGRAM_BEG", "RSP_WAIT_BEG", "FENCE_BEG", "PASS_BEG", "TOKEN_BEG"):
        open_[(ty[:-4], a if ty != "STAGE_BEG" else a)] = (t, d)
    elif ty.endswith("_END") and ty != "TOKEN_END" or ty == "TOKEN_END":
        key = (ty[:-4], a)
        if key in open_:
            b, dd = open_.pop(key)
            x, y = max(b, lo), min(t, hi)
            if y > x: st[f"{ty[:-4]}:{dd or a}"] += y - x
    if lo <= t <= hi and ty not in ("CACHE_BEG", "CACHE_END", "RSP_SUBMIT", "RSP_WAIT_BEG", "RSP_WAIT_END", "STAGE_BEG", "STAGE_END"):
        print(f"  +{(t - lo) * 1000 / TPS:8.3f} {s:4s} {ty:14s} {a} {d}")
for k, v in sorted(st.items(), key=lambda kv: -kv[1])[:14]:
    print(f"  in-gap {k:28s} {v * 1000 / TPS:8.3f} ms")
