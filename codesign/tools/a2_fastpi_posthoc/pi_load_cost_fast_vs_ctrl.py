"""Post-hoc MEAS-PHYS diagnostic (t64-codesign 2026-10-24): per-load PI cost in the A2 fast-PI ROM (a2f) vs control ROM (a2c).
Tests the HYPOTHESIS that the fast ROM carries a per-DMA fixed cost (DOM1 reconfigure / status poll) that Tick's uniform rate
scaling removes. Reads captures only, writes nothing. Usage: python3 pi_load_cost_fast_vs_ctrl.py CASE INDEX.jsonl
Per timed period (tokens 1->3): PI_ISSUE->PI_COMPLETE span per logical load, ISR_ENTER->ISR_EXIT spans, issue->first ISR."""
import csv, json, sys
from pathlib import Path
from statistics import mean
T = 46_875  # ticks per ms
case, index = sys.argv[1], Path(sys.argv[2])
runs = {"a2f": [], "a2c": []}
for line in index.read_text().splitlines():
    j = json.loads(line); runs[j["label"][:3]].append(j["capture"])
def stats(cap):
    rows = [(int(r["t_ticks"]), r["type"], int(r["arg"])) for r in csv.DictReader(open(Path(cap) / "trace" / f"{case}.csv"))]
    b = [t for t, ty, _ in rows if ty == "TOKEN_BEG"]; lo, hi = b[1], b[3]
    iss = [(t, a) for t, ty, a in rows if ty == "PI_ISSUE" and lo <= t < hi]
    comp = {a: t for t, ty, a in rows if ty == "PI_COMPLETE" and lo <= t < hi + 10 * T * 100}
    span = [(comp[a] - t) / T for t, a in iss if a in comp]
    en = [t for t, ty, _ in rows if ty == "ISR_ENTER" and lo <= t < hi]; ex = [t for t, ty, _ in rows if ty == "ISR_EXIT" and lo <= t < hi]
    isr = [(y - x) / T for x, y in zip(en, ex)]
    lat = []
    for t, a in iss:
        nxt = next((e for e in en if e >= t), None)
        if nxt is not None: lat.append((nxt - t) / T)
    return dict(loads=len(iss) / 2, span=mean(span), isr_n=len(isr) / 2, isr_mean_us=mean(isr) * 1000, isr_total_ms=sum(isr) / 2,
                issue_to_isr=mean(lat), pi_busy_ms=sum(span) / 2)
out = {}
for lab, caps in runs.items():
    s = [stats(c) for c in caps]
    out[lab] = {k: mean(x[k] for x in s) for k in s[0]}
    print(lab, len(caps), "rounds", {k: round(v, 4) for k, v in out[lab].items()})
f, c = out["a2f"], out["a2c"]
print(f"fast/ctrl: per-load span {f['span']/c['span']:.5f}  PI busy/token {f['pi_busy_ms']:.3f} vs {c['pi_busy_ms']:.3f} (diff {f['pi_busy_ms']-c['pi_busy_ms']:+.3f} ms)")
print(f"ISR/token: fast {f['isr_total_ms']:.3f} ms ({f['isr_n']:.1f} ISR), ctrl {c['isr_total_ms']:.3f} ms ({c['isr_n']:.1f} ISR)")
