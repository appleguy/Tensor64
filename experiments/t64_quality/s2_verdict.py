#!/usr/bin/env python3
"""S2 verdict (ledger 'S2 PRE-REGISTERED' 17:5x). Python only because it is a 30-line calculation over 4 small JSONL files.
Arms B4,B5 (baseline stack incl. --moe-telemetry-log-only) and F4,F5 (+ --s2-no-sync); F:\\z-tmp\\s1\\run_<arm>\\progress.jsonl via `wrx exec`.
Rule: PASS iff per-interval median tok/s ratio F/B (steps 100-700) >= 1.05 AND |D| <= 0.0027 + 1.96*s_pool (s_pool frozen = S1c value)
AND peak(F) <= peak(B) + 0.5 GB AND nonfinite 0; D = mean(F4,F5)-mean(B4,B5) of mean loss over steps 300-700.
Noise check: |B4-B5| > 0.02 => stack too noisy, rerun at >= 3000 steps with a new pre-registration."""
import datetime, json, statistics as st, subprocess, sys
BASE = sys.argv[1:3] or ["B4", "B5"]  # S2b: pass L6 L7 (baseline WITH --moe-telemetry-log-only)
S_POOL = 0.008761853523113284
def rows(arm):
    out = subprocess.run(["wrx", "exec", "--", "cmd", "/c", "type", rf"F:\z-tmp\s1\run_{arm}\progress.jsonl"],
                         capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.startswith('{') and '"loss"' in l]
def meanloss(r): return st.mean(x["loss"] for x in r if 300 <= x["step"] <= 700)
def _t(x): return datetime.datetime.fromisoformat(x["time"]).timestamp()
def interval(r):
    r = [x for x in r if 50 <= x["step"] <= 700]
    return [(b["tokens_seen"]-a["tokens_seen"])/max(1e-9, _t(b)-_t(a)) for a, b in zip(r, r[1:]) if b["step"] > 100]
arms = {a: rows(a) for a in BASE + ["F4", "F5"]}
m = {a: meanloss(r) for a, r in arms.items()}
D = st.mean([m["F4"], m["F5"]]) - st.mean([m[BASE[0]], m[BASE[1]]])
bound = 0.0027 + 1.96 * S_POOL
ratio = st.median(sum((interval(arms[a]) for a in ["F4", "F5"]), [])) / st.median(sum((interval(arms[a]) for a in BASE), []))
peak = max(x["gpu_peak_gb"] for a in ["F4","F5"] for x in arms[a]) - max(x["gpu_peak_gb"] for a in BASE for x in arms[a])
nonf = max(x["nonfinite_total"] for r in arms.values() for x in r)
noisy = abs(m[BASE[0]] - m[BASE[1]]) > 0.02
print(json.dumps({"mean_loss_300_700": m, "D": D, "bound": bound, "ratio_FB": ratio, "peak_delta_gb": peak, "nonfinite_max": nonf,
                  "baseline_repeat_diff": abs(m[BASE[0]] - m[BASE[1]]), "too_noisy": noisy,
                  "pass": (not noisy) and ratio >= 1.05 and abs(D) <= bound and peak <= 0.5 and nonf == 0}, indent=1))
