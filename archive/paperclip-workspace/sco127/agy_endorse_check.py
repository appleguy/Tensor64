#!/usr/bin/env python3
"""Read-only check of backends/agy/dispatch.py's exactly-once guard against live
SCO-254/255/256 snapshots (SCO-127, Tensor64 Lead). No model call, no Paperclip write,
no write to backends/agy/runs. Usage: python3 -I agy_endorse_check.py <snapshot-dir>
"""
import importlib.util, json, sys
from pathlib import Path

DISPATCH = Path("/Volumes/NVM/Paperclip/backends/agy/dispatch.py")
spec = importlib.util.spec_from_file_location("agy_dispatch", DISPATCH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
snap = Path(sys.argv[1])
LEVEL = {"SCO-254": "low", "SCO-255": "medium", "SCO-256": "high"}

def load(name):
    return json.loads((snap / name).read_text())

rows = []
for ident, level in LEVEL.items():
    issue = load(f"{ident}.issue.json")
    comments = load(f"{ident}.comments.json")
    agent = issue["assigneeAgentId"]
    _, fp, req, state, receipt = mod.request_identity(issue, comments, level, agent)
    rows.append((ident, issue["status"], level, req[:8], state,
                 (receipt or {}).get("runId", "-")[:8]))
    # counterfactuals on the same real data
    # 1) Lead review/ack comment added after everything (a non-receipt comment)
    extra = {"id": "zzzz-lead-ack", "createdAt": "2026-10-31T00:00:00.000Z", "body": "ack"}
    _, _, req2, state2, _ = mod.request_identity(issue, comments + [extra], level, agent)
    rows.append((ident, "+ack comment", level, req2[:8], state2, "-"))
    # 2) a user-typed imitation of an AGY comment (no createdByRunId) must not count
    fake = {"id": "fake", "createdAt": "2026-10-31T00:00:00.000Z",
            "body": "AGY Gemini Flash Low output. Run 00000000-0000-4000-8000-000000000000. SHA-256: " + "0" * 64}
    _, _, req3, state3, _ = mod.request_identity(issue, comments + [fake], level, agent)
    rows.append((ident, "+fake AGY comment", level, req3[:8], state3, "-"))

print(f"{'issue':8} {'status/variant':18} {'lvl':6} {'request':9} {'state':22} receipt")
for r in rows:
    print(f"{r[0]:8} {r[1]:18} {r[2]:6} {r[3]:9} {r[4]:22} {r[5]}")
