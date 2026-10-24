"""Post-hoc MEAS-PHYS check of the hook-order audit's M1 and M8 windows (t64-codesign 2026-10-24). Read-only.
For each capture/case, tokens 1..3: which PI_ISSUE events fall (M8) between the last PASS_END and TOKEN_END, and (M1) between a
group-boundary PASS_END (arg%4==3) and the following FENCE_BEG. A PI_ISSUE inside a window means the ROM issued from the
chain_pass_start()/chain_token_end() poll there, which Tick's legacy order (release at PASS_BEG / TOKEN_END) cannot reproduce.
Usage: python3 pi_issue_windows.py CASE CAPTURE_DIR [...]"""
import csv, sys
from pathlib import Path
T = 46_875
case = sys.argv[1]
for cap in sys.argv[2:]:
    rows = [(int(r["t_ticks"]), r["type"], int(r["arg"])) for r in csv.DictReader(open(Path(cap) / "trace" / f"{case}.csv"))]
    b = [t for t, ty, _ in rows if ty == "TOKEN_BEG"]
    m8, m1, nm8, nm1 = [], [], 0, 0
    for i in range(1, len(b)):
        lo, hi = b[i], b[i + 1] if i + 1 < len(b) else 1 << 62
        ev = [(t, ty, a) for t, ty, a in rows if lo <= t < hi]
        last_pe = next((t for t, ty, a in reversed(ev) if ty == "PASS_END" and a == 19), None)
        te = next((t for t, ty, a in ev if ty == "TOKEN_END"), None)
        if last_pe and te:
            nm8 += 1; m8 += [(round((t - last_pe) / T, 3), round((te - t) / T, 3)) for t, ty, a in ev if ty == "PI_ISSUE" and last_pe <= t <= te]
        for j, (t, ty, a) in enumerate(ev):
            if ty == "PASS_END" and a % 4 == 3 and a != 19:
                fb = next((x for x in ev[j:] if x[1] == "FENCE_BEG"), None)
                if fb is None: continue
                nm1 += 1; m1 += [(round((x[0] - t) / T, 3), round((fb[0] - x[0]) / T, 3)) for x in ev[j:] if x[1] == "PI_ISSUE" and t <= x[0] <= fb[0]]
    print(f"{Path(cap).name[-14:]} {case}: M8 windows {nm8}, PI_ISSUE inside: {len(m8)} (ms after PASS_END, ms before TOKEN_END) {m8[:4]}")
    print(f"{'':14s} {case}: M1 windows {nm1}, PI_ISSUE inside: {len(m1)} (ms after PASS_END, ms before FENCE_BEG) {m1[:4]}")
