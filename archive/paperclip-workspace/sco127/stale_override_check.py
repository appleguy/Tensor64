#!/usr/bin/env python3
"""List open issues assigned to this (Claude) agent that still carry a gpt-* model override.

A Codex task keeps its `assigneeAdapterOverrides.adapterConfig.model` when it is reassigned to a
Claude lane, and the next run then fails with "selected model (gpt-...) may not exist" and the
issue goes blocked (SCO-80/140/173 at 10:08Z, SCO-232 at 23:43Z). Run at each wake.
usage: python3 sco127/stale_override_check.py [--fix]   (--fix clears only the override, nothing else)
"""
import json, os, subprocess, sys

ME = os.environ.get("PAPERCLIP_AGENT_ID", "bddd515a-8353-4133-bd35-017c22b334f3")
CO = os.environ.get("PAPERCLIP_COMPANY_ID", "55cef09f-ec08-4e71-8e7f-2afb4a912ce8")
fix = "--fix" in sys.argv


def api(*args):
    return subprocess.run(["api", *args], capture_output=True, text=True, check=True).stdout


issues = json.loads(api("GET", f"/api/companies/{CO}/issues?assigneeAgentId={ME}"
                        "&status=todo,in_progress,blocked,in_review&limit=200"))
bad = []
for i in issues:
    cfg = ((i.get("assigneeAdapterOverrides") or {}).get("adapterConfig") or {})
    model = cfg.get("model") or ""
    if model.startswith("gpt-"):
        bad.append((i["identifier"], i["status"], model))
for ident, status, model in bad:
    print(f"STALE {ident} {status} model={model}")
    if fix:
        api("PATCH", f"/api/issues/{ident}", json.dumps({"assigneeAdapterOverrides": None}), ".identifier")
        print(f"  cleared override on {ident}")
print(f"checked {len(issues)} open issues assigned to me; stale overrides: {len(bad)}")
