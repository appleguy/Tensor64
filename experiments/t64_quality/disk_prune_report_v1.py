#!/usr/bin/env python3
"""READ-ONLY report of T:\\z-scratch\\t64q1\\runs disk use and checkpoints that are safe to prune. Deletes nothing.

Rules (conservative): never list final.pt or receipt/progress/contract files; never touch a run that is queued/running; for a SUCCEEDED run
 (a) latest.pt is a redundant resumable duplicate of final.pt (+optimizer state) -> prunable;
 (b) intermediate ckpt_step_*.pt are prunable once no queued/running factual_eval/eval row still references that step
     (the queue's own --keep-ckpts already bounds them; this lists what is still on disk beyond the newest `keep`).
Usage: disk_prune_report_v1.py --runs DIR --state state.json [--keep 1] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

GIB = 1 << 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--keep", type=int, default=1, help="intermediate ckpt_step files to keep per succeeded run (newest N)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    st = json.loads(a.state.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in st["jobs"]}
    app = st.get("appended", {})
    pending_steps = {}
    for jid, ent in app.items():
        fe = ent.get("factual_eval")
        if fe and rows.get(jid, {}).get("state") in ("queued", "running") and "checkpoint_step" in fe:
            pending_steps.setdefault(fe["of"], set()).add(fe["checkpoint_step"])
    out, total_prunable, total = [], 0, 0
    for d in sorted(a.runs.glob("longq_*_20261013")):
        jid = d.name[len("longq_"):-len("_20261013")]
        state = rows.get(jid, {}).get("state", "unknown")
        files = [(f.name, f.stat().st_size) for f in d.iterdir() if f.is_file()]
        size = sum(s for _, s in files)
        total += size
        prunable = []
        if state == "succeeded" and (d / "final.pt").is_file():
            for n, s in files:
                if n == "latest.pt":
                    prunable.append((n, s, "redundant resumable duplicate of final.pt"))
            steps = sorted(((int(m.group(1)), n, s) for n, s in files for m in [re.fullmatch(r"ckpt_step_(\d+)\.pt", n)] if m))
            for step, n, s in steps[:max(0, len(steps) - a.keep)]:
                if step in pending_steps.get(jid, set()):
                    continue
                prunable.append((n, s, "intermediate checkpoint beyond newest %d; no queued eval references it" % a.keep))
        pr = sum(s for _, s, _ in prunable)
        total_prunable += pr
        out.append({"run": jid, "state": state, "size_gib": round(size / GIB, 2), "prunable_gib": round(pr / GIB, 2),
                    "prunable_files": [{"file": n, "gib": round(s / GIB, 3), "why": w} for n, s, w in prunable]})
    rep = {"runs_dir": str(a.runs), "total_runs_gib": round(total / GIB, 2), "total_prunable_gib": round(total_prunable / GIB, 2),
           "keep_intermediate": a.keep, "note": "READ-ONLY listing; nothing deleted. final.pt is never listed.", "runs": [r for r in out if r["prunable_gib"] or r["size_gib"] > 1]}
    txt = json.dumps(rep, indent=1)
    if a.out:
        a.out.write_text(txt + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "runs"}, indent=1))
    for r in sorted(rep["runs"], key=lambda x: -x["prunable_gib"])[:25]:
        print(f"{r['run']:48s} state={r['state']:10s} size={r['size_gib']:6.2f} GiB prunable={r['prunable_gib']:6.2f} GiB {[p['file'] for p in r['prunable_files']]}")


if __name__ == "__main__":
    main()
