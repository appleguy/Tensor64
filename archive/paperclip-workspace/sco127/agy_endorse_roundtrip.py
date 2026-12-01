#!/usr/bin/env python3
"""Round-trip check of backends/agy/dispatch.py exactly-once behaviour on LIVE issue snapshots
(SCO-127, Tensor64 Lead). The agy subprocess and every Paperclip call are faked; ROOT points
at a throw-away directory, so nothing is written to backends/agy/runs and no model runs.
Usage: python3 -I agy_endorse_roundtrip.py <snapshot-dir>
"""
import contextlib, importlib.util, io, json, subprocess, sys, tempfile
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("agy_dispatch", "/Volumes/NVM/Paperclip/backends/agy/dispatch.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
snap = Path(sys.argv[1])
issue = json.loads((snap / "SCO-256.issue.json").read_text())
base_comments = json.loads((snap / "SCO-256.comments.json").read_text())
AGENT = issue["assigneeAgentId"]
R1, R2, R3 = ("11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222",
              "33333333-3333-4333-8333-333333333333")
results = []

def env(run):
    return {"PAPERCLIP_AGENT_ID": AGENT, "PAPERCLIP_RUN_ID": run, "PAPERCLIP_TASK_ID": issue["id"],
            "PAPERCLIP_API_URL": "http://localhost:3100", "PAPERCLIP_API_KEY": "FAKE_NEVER_SENT"}

def make_api(live_issue, comments, calls, post_fails=False, patch_fails=True):
    def fake(method, route, payload=None):
        calls.append((method, route))
        if method == "GET" and route == ".":
            return live_issue
        if method == "GET":
            return comments
        if method == "POST":
            if post_fails:
                raise RuntimeError("network lost after send")
            comments.append({"id": "posted-%d" % len(comments), "createdAt": "2026-10-30T00:50:00.000Z",
                             "createdByRunId": RUNNOW[0], "body": payload["body"]})
            return {}
        if method == "PATCH":
            if patch_fails:
                raise RuntimeError("403 Board access required")
            return {}
    return fake

RUNNOW = [R1]
agy_calls = []
def fake_agy(*a, **k):
    agy_calls.append(1)
    return subprocess.CompletedProcess(args=["agy"], returncode=0,
        stdout=json.dumps({"status": "SUCCESS", "response": "inline answer text", "usage": {}, "duration_seconds": 1}))

def run_main(tmp, run, live_issue, comments, **kw):
    RUNNOW[0] = run
    calls = []
    out, err = io.StringIO(), io.StringIO()
    exc = None
    with patch.object(mod, "ROOT", Path(tmp)), patch.dict(mod.os.environ, env(run)), \
         patch.object(mod, "api", side_effect=make_api(live_issue, comments, calls, **kw)), \
         patch.object(mod.subprocess, "run", side_effect=fake_agy), \
         patch.object(mod.sys, "argv", ["dispatch.py", "high"]), \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            mod.main()
        except Exception as e:
            exc = e
    return calls, out.getvalue(), exc

def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))

inprog = {**issue, "status": "in_progress"}

with tempfile.TemporaryDirectory() as tmp:
    # A: first wake on the real pending request (todo issue would be refused: see E)
    comments = [dict(c) for c in base_comments]
    n0 = len(agy_calls)
    calls, out, exc = run_main(tmp, R1, inprog, comments)
    check("A one agy call, one POST on pending request",
          exc is None and len(agy_calls) - n0 == 1 and sum(1 for m, _ in calls if m == "POST") == 1,
          f"exc={exc!r} posts={sum(1 for m,_ in calls if m=='POST')}")
    check("A PATCH denied does not fail the run (reviewTransition deferred)",
          exc is None and '"reviewTransition": "deferred"' in out, out.strip()[:120])
    # B: second wake on same request, the issue still in_progress because the PATCH was denied
    n1 = len(agy_calls)
    calls, out, exc = run_main(tmp, R2, inprog, comments)
    check("B repeat wake: no agy call, no POST, already_posted",
          exc is None and len(agy_calls) == n1 and not any(m == "POST" for m, _ in calls)
          and '"already_posted"' in out, f"exc={exc!r} out={out.strip()[:100]}")
    # B2: a new Lead comment IS a new request and runs once
    comments.append({"id": "lead-new", "createdAt": "2026-10-30T01:00:00.000Z", "body": "narrower follow-up"})
    n2 = len(agy_calls)
    calls, out, exc = run_main(tmp, R3, inprog, comments)
    check("B2 new Lead comment is a new request (one agy call, one POST)",
          exc is None and len(agy_calls) - n2 == 1 and sum(1 for m, _ in calls if m == "POST") == 1,
          f"exc={exc!r}")

with tempfile.TemporaryDirectory() as tmp:
    # C: POST lost after the reply was saved
    comments = [dict(c) for c in base_comments]
    n0 = len(agy_calls)
    calls, out, exc = run_main(tmp, R1, inprog, comments, post_fails=True)
    check("C POST failure exits nonzero path (exception) with reply preserved",
          exc is not None and (Path(tmp) / "runs" / (R1 + ".reply.md")).read_text() == "inline answer text\n", repr(exc))
    n1 = len(agy_calls)
    calls, out, exc = run_main(tmp, R2, inprog, comments, post_fails=True)
    check("C re-wake after lost POST: no second agy call, refuses blind repost",
          exc is not None and "never re-run inference" in str(exc) and len(agy_calls) == n1, repr(exc))

with tempfile.TemporaryDirectory() as tmp:
    # E: live pending issues are 'todo' today
    comments = [dict(c) for c in base_comments]
    n0 = len(agy_calls)
    calls, out, exc = run_main(tmp, R1, issue, comments)
    check("E issue in 'todo': refused before any inference",
          exc is not None and "not in_progress" in str(exc) and len(agy_calls) == n0, repr(exc))

width = max(len(r[0]) for r in results)
for name, ok, detail in results:
    print(("PASS " if ok else "FAIL ") + name.ljust(width) + ("" if ok else "  <- " + detail))
sys.exit(0 if all(r[1] for r in results) else 1)
