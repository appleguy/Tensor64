#!/usr/bin/env python3
"""Fail-closed, temporary Paperclip renderer queue guard. No model/provider calls."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

COMPANY = "55cef09f-ec08-4e71-8e7f-2afb4a912ce8"
PROJECT = "3fc929dc-4663-41c9-b3b4-a5022901d135"
LEAD = "bddd515a-8353-4133-bd35-017c22b334f3"
RUNTIME = "a4222e05-4839-4fde-bf8a-fe2b3c8a6d17"
DEADLINE = dt.datetime(2026, 11, 3, 12, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
NODE = "/opt/homebrew/bin/node"
CLI = "/Volumes/NVM/Paperclip/cli/current/node_modules/paperclipai/dist/index.js"
STATE_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/state/markdown_renderer_guard")
QUEUE = {
    LEAD: (
        ("SCO-500", ("SCO-488", "SCO-489")),
        ("SCO-501", ("SCO-500", "SCO-497")),
        ("SCO-502", ("SCO-501", "SCO-498")),
    ),
    RUNTIME: (
        ("SCO-497", ("SCO-489",)),
        ("SCO-498", ("SCO-497",)),
        ("SCO-499", ("SCO-498",)),
    ),
}


def call(*args: str) -> object:
    """CLI obtains its own Board credential; never disclose or pass a secret."""
    result = subprocess.run(
        [NODE, CLI, *args, "--json"],
        capture_output=True,
        text=True,
        timeout=35,
        check=False,
        cwd="/Volumes/NVM/AI_Coding_Projects/Tensor64",
    )
    if result.returncode:
        raise RuntimeError(
            "Paperclip CLI failed (" + " ".join(args[:2]) + "): " +
            (result.stderr or result.stdout)[:300]
        )
    data = json.loads(result.stdout)
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError("Paperclip API rejected request")
    return data


def log(event: dict) -> None:
    event = {"at": dt.datetime.now(dt.timezone.utc).isoformat(), **event}
    line = json.dumps(event, sort_keys=True) + "\n"
    with (STATE_DIR / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(line)
    print(line, end="", flush=True)


def collection(obj: object) -> list[dict]:
    if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
        return obj
    raise RuntimeError("Paperclip returned an unexpected issue/run collection")


def live(ident: str) -> bool:
    runs = collection(call("issue", "live-runs", ident))
    return any(run.get("status") in ("running", "queued") for run in runs)


def check_agent(agent_id: str, statuses: dict[str, dict], dry_run: bool) -> None:
    label = "lead" if agent_id == LEAD else "runtime"
    waiting = [(name, deps) for name, deps in QUEUE[agent_id]
               if statuses.get(name, {}).get("status") != "done"]
    if not waiting:
        log({"agent": label, "result": "queue_complete"})
        return
    target, prerequisites = waiting[0]
    issue = statuses.get(target)
    if not issue:
        log({"agent": label, "target": target, "result": "missing_target"})
        return
    if issue.get("status") != "backlog":
        log({"agent": label, "target": target, "result": "not_backlog",
             "status": issue.get("status")})
        return
    missing = [x for x in prerequisites
               if statuses.get(x, {}).get("status") != "done"]
    if missing:
        log({"agent": label, "target": target, "result": "dependencies_not_done",
             "prerequisites": missing})
        return

    agent = call("agent", "get", agent_id)
    if not isinstance(agent, dict):
        raise RuntimeError("Unrecognized agent response")
    if agent.get("status") != "idle" or agent.get("lifecycleState") != "ready":
        log({"agent": label, "target": target, "result": "agent_not_idle",
             "agentStatus": agent.get("status"),
             "lifecycle": agent.get("lifecycleState")})
        return

    agent_issues = collection(call("issue", "list", "-C", COMPANY,
                                   "--assignee-agent-id", agent_id))
    pending = [x.get("identifier") for x in agent_issues
               if x.get("status") == "todo"]
    if pending:
        log({"agent": label, "target": target, "result": "other_todo",
             "issues": pending[:12]})
        return
    # A stale in_progress issue is not itself an active inference run; check
    # actual run receipts before allowing a new dispatch.
    open_issues = [x.get("identifier") for x in agent_issues
                   if x.get("status") in ("in_progress", "in_review", "blocked")]
    if len(open_issues) > 15:
        log({"agent": label, "target": target, "result": "too_many_open_issues"})
        return
    for identifier in open_issues:
        if not isinstance(identifier, str) or live(identifier):
            log({"agent": label, "target": target, "result": "another_live_run",
                 "issue": identifier})
            return

    # Re-read target and assignee immediately before mutating. The allowable
    # transition is EXACTLY backlog -> todo for one of the six known issues.
    fresh = call("issue", "get", target)
    agent_now = call("agent", "get", agent_id)
    if not isinstance(fresh, dict) or not isinstance(agent_now, dict):
        raise RuntimeError("Unexpected final validation response")
    if (fresh.get("status") != "backlog"
            or fresh.get("assigneeAgentId") != agent_id
            or fresh.get("projectId") != PROJECT
            or agent_now.get("status") != "idle"
            or agent_now.get("lifecycleState") != "ready"):
        log({"agent": label, "target": target, "result": "changed_during_recheck"})
        return
    if dry_run:
        log({"agent": label, "target": target, "result": "eligible_dry_run"})
        return
    changed = call("issue", "update", target, "--status", "todo")
    verified = call("issue", "get", target)
    if not isinstance(changed, dict) or not isinstance(verified, dict):
        raise RuntimeError("Promotion response could not be verified")
    if verified.get("status") not in ("todo", "in_progress"):
        raise RuntimeError("Promotion returned but issue did not enter queue")
    log({"agent": label, "target": target, "result": "promoted",
         "current_status": verified.get("status")})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", action="store_true",
                        help="Allow the narrowly-defined backlog-to-todo transition")
    args = parser.parse_args()

    STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(STATE_DIR, 0o700)
    with (STATE_DIR / "lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log({"result": "other_guard_active"})
            return 0
        now = dt.datetime.now(ZoneInfo("America/Los_Angeles"))
        if now >= DEADLINE:
            log({"result": "expired", "deadline": DEADLINE.isoformat()})
            if os.getenv("T64_QUEUE_GUARD_LAUNCHD") == "1":
                # Retire this *one* temporary service without touching Paperclip.
                label = "com.tensor64.markdown-queue-guard"
                plist = Path.home() / "Library" / "LaunchAgents" / (label + ".plist")
                try:
                    plist.unlink(missing_ok=True)
                    subprocess.Popen(["/bin/launchctl", "bootout",
                                      f"gui/{os.getuid()}/{label}"],
                                     stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL,
                                     start_new_session=True)
                except OSError as exc:
                    log({"result": "expired_cleanup_warning", "error": str(exc)[:160]})
            return 0
        try:
            issues = collection(call("issue", "list", "-C", COMPANY,
                                     "--project-id", PROJECT))
            statuses = {x.get("identifier"): x for x in issues}
            targets = {k for rows in QUEUE.values()
                       for ident, deps in rows for k in (ident, *deps)}
            if not targets.issubset(statuses):
                raise RuntimeError("Required queue/dependency issue missing from project")
            for agent in (RUNTIME, LEAD):
                check_agent(agent, statuses, dry_run=not args.promote)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            log({"result": "error_no_mutation", "error": str(exc)[:250]})
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
