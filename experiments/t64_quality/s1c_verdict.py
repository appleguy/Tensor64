#!/usr/bin/env python3
"""S1c verdict (ledger 15:4x rule). Python used only because it is a 40-line calculation over 8 small JSONL files.
Fetches F:\\z-tmp\\s1\\run_<arm>\\progress.jsonl via `wrx exec`; arms B,Bp,B2,B3 (flag off) and F,Fp,F2,F3 (flag on).
Rule: PASS iff median per-interval tok/s ratio F/B (steps 100-700, new runs) >= 1.10 AND |D| <= 0.0027 + 1.96*s_pool
AND peak mem <= +0.5 GB AND nonfinite 0. D = mean(F2,F3)-mean(B2,B3) of mean loss over steps 300-700;
s_pool^2 = pooled variance of same-arm mean losses over {B,Bp,B2,B3} and {F,Fp,F2,F3} (6 dof)."""
import json, statistics as st, subprocess, sys
def rows(arm):
    out = subprocess.run(["wrx", "exec", "--", "cmd", "/c", "type", rf"F:\z-tmp\s1\run_{arm}\progress.jsonl"],
                         capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.startswith('{') and '"loss"' in l]
def meanloss(r): return st.mean(x["loss"] for x in r if 300 <= x["step"] <= 700)
def interval(r):
    r = [x for x in r if 50 <= x["step"] <= 700]
    return [(b["tokens_seen"]-a["tokens_seen"])/max(1e-9, _t(b)-_t(a)) for a, b in zip(r, r[1:]) if b["step"] > 100]
def _t(x):
    import datetime; return datetime.datetime.fromisoformat(x["time"]).timestamp()
arms = {a: rows(a) for a in ["B", "Bp", "B2", "B3", "F", "Fp", "F2", "F3"]}
m = {a: meanloss(r) for a, r in arms.items()}
var = lambda v: st.variance(v)
s2 = (3*var([m[a] for a in ["B","Bp","B2","B3"]]) + 3*var([m[a] for a in ["F","Fp","F2","F3"]])) / 6
s = s2 ** 0.5
D = st.mean([m["F2"], m["F3"]]) - st.mean([m["B2"], m["B3"]])
bound = 0.0027 + 1.96 * s
ratio = st.median(sum((interval(arms[a]) for a in ["F2", "F3"]), [])) / st.median(sum((interval(arms[a]) for a in ["B2", "B3"]), []))
peak = max(x["gpu_peak_gb"] for a in ["F2","F3"] for x in arms[a]) - max(x["gpu_peak_gb"] for a in ["B2","B3"] for x in arms[a])
nonf = max(x["nonfinite_total"] for r in arms.values() for x in r)
print(json.dumps({"mean_loss_300_700": m, "s_pool": s, "D": D, "bound": bound, "ratio_FB": ratio, "peak_delta_gb": peak, "nonfinite_max": nonf,
                  "pass": ratio >= 1.10 and abs(D) <= bound and peak <= 0.5 and nonf == 0}, indent=1))
