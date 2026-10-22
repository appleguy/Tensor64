#!/usr/bin/env python3
"""Score a frozen ares-based RSP prediction (frozen/*_rsp_prediction_v1.json) against console captures (MEASURED-PHYS).

Usage: score_rsp_prediction_v1.py PREDICTION.json CAPTURE_DIR [CAPTURE_DIR ...] [--json OUT]
Per submit position: MEASURED-PHYS median of WAIT_END - SUBMIT over waited instances (all tokens, all captures). Classes group
positions by (stage, kind, predicted ms rounded to 0.1). Pass rule is read from the correction file named in the prediction.
"""
import argparse, csv, json, statistics as st
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("pred"); ap.add_argument("captures", nargs="+"); ap.add_argument("--json")
ap.add_argument("--min-wait", type=int, default=10000)
a = ap.parse_args()
P = json.loads(Path(a.pred).read_text())
phys = defaultdict(list); unwaited = defaultdict(int); n_tok = 0
for cap in a.captures:
    subs, stage, tok = [], None, -1
    for e in csv.DictReader(open(Path(cap) / "trace" / f"{P['case']}.csv")):
        if e["engine_src"] != "main": continue
        t = e["type"]
        if t == "TOKEN_BEG": tok = int(e["arg"])
        elif t == "STAGE_BEG": stage = e["detail"]
        elif t == "RSP_SUBMIT": subs.append({"tok": tok, "kind": int(e["arg"]) >> 12, "stage": stage, "sub": int(e["t_ticks"])})
        elif t == "RSP_WAIT_BEG": subs[-1]["wb"] = int(e["t_ticks"])
        elif t == "RSP_WAIT_END": subs[-1]["we"] = int(e["t_ticks"])
    by = defaultdict(list)
    for s in subs: by[s["tok"]].append(s)
    for k in sorted(by):
        if k < 0: continue
        toks = by[k]; n_tok += 1
        assert len(toks) == P["submits_per_token"], f"{cap}: {len(toks)} submits"
        for p, s in enumerate(toks):
            q = P["positions"][p]
            assert (s["stage"], s["kind"]) == (q["stage"], q["kind"]), f"{cap} pos {p} differs"
            if s["we"] - s["wb"] > a.min_wait: phys[p].append((s["we"] - s["sub"]) / 46.875e3)
            else: unwaited[p] += 1
cls = defaultdict(lambda: {"positions": 0, "pred": 0.0, "raw": 0.0, "phys": 0.0})
tp = tr = tm = 0.0
for q in P["positions"]:
    p = q["pos"]
    if q.get("pred_phys_ms") is None or not phys[p]: continue
    m = st.median(phys[p]); c = cls[(q["stage"], q["kind"], round(q["pred_phys_ms"], 1))]
    c["positions"] += 1; c["pred"] += q["pred_phys_ms"]; c["raw"] += q["ares_ms"]; c["phys"] += m
    tp += q["pred_phys_ms"]; tr += q["ares_ms"]; tm += m
pct = lambda x, y: round(100 * (x - y) / y, 2)
classes = [{"stage": s, "kind": k, "positions_per_token": c["positions"], "pred_ms": round(c["pred"] / c["positions"], 4),
            "phys_ms": round(c["phys"] / c["positions"], 4), "err_pct": pct(c["pred"], c["phys"]), "raw_ares_err_pct": pct(c["raw"], c["phys"])}
           for (s, k, _), c in sorted(cls.items(), key=lambda kv: -kv[1]["phys"])]
worst = max(abs(c["err_pct"]) for c in classes)
out = {"label": "frozen ares+correction prediction vs MEASURED-PHYS", "prediction": a.pred, "captures": [Path(c).name for c in a.captures],
       "tokens_scored": n_tok, "unwaited_instances": sum(unwaited.values()),
       "per_token_waited_rsp_ms": {"pred": round(tp, 3), "raw_ares": round(tr, 3), "phys": round(tm, 3),
                                   "err_pct": pct(tp, tm), "raw_ares_err_pct": pct(tr, tm)},
       "worst_class_abs_err_pct": worst,
       "verdict": "PASS" if worst <= 2.0 and abs(pct(tp, tm)) <= 1.5 else "FAIL", "classes": classes}
print(json.dumps(out, indent=1))
if a.json: Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
