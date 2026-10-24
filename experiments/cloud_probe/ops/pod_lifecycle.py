#!/usr/bin/env python3
"""RunPod Pod Lifecycle hardening: pre-creation journaling, idempotent termination, and reaping.

Per 2026-10-24 survey and owner requirements:
- Journal (JSONL under /Volumes/NVM/AI_Agent_Runtime/state/runpod/pod_journal.jsonl) written
  BEFORE create with unique pod name + hard deadline.
- Pod ID appended to journal after create.
- Idempotent terminate_and_poll(api, pod_id) retries delete and polls until API confirms absence.
- CLI: python3 pod_lifecycle.py reap [--live] lists expired journaled pods and deletes them only with --live.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

DEFAULT_JOURNAL_PATH = Path("/Volumes/NVM/AI_Agent_Runtime/state/runpod/pod_journal.jsonl")


def get_journal_path() -> Path:
    env_override = os.environ.get("RUNPOD_JOURNAL_PATH")
    if env_override:
        return Path(env_override)
    return DEFAULT_JOURNAL_PATH


def _append_journal_entry(entry: dict[str, Any], journal_path: Path | None = None) -> None:
    p = journal_path or get_journal_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def record_intent(
    pod_name: str,
    deadline_ts: float | int,
    tool: str = "",
    meta: dict[str, Any] | None = None,
    journal_path: Path | None = None,
) -> dict[str, Any]:
    """Write journal entry BEFORE calling create."""
    entry = {
        "ts": time.strftime("%FT%T%z"),
        "epoch_s": round(time.time(), 3),
        "event": "intent",
        "pod_name": pod_name,
        "deadline_ts": round(float(deadline_ts), 3),
        "tool": tool,
        "meta": meta or {},
    }
    _append_journal_entry(entry, journal_path)
    return entry


def record_created(
    pod_name: str,
    pod_id: str,
    deadline_ts: float | int | None = None,
    tool: str = "",
    meta: dict[str, Any] | None = None,
    journal_path: Path | None = None,
) -> dict[str, Any]:
    """Append journal entry immediately after pod create succeeds."""
    entry = {
        "ts": time.strftime("%FT%T%z"),
        "epoch_s": round(time.time(), 3),
        "event": "created",
        "pod_name": pod_name,
        "pod_id": pod_id,
        "deadline_ts": round(float(deadline_ts), 3) if deadline_ts is not None else None,
        "tool": tool,
        "meta": meta or {},
    }
    _append_journal_entry(entry, journal_path)
    return entry


def record_terminated(
    pod_id: str,
    verified_absent: bool,
    pod_name: str = "",
    reason: str = "",
    journal_path: Path | None = None,
) -> dict[str, Any]:
    """Append journal entry after termination attempt completes."""
    entry = {
        "ts": time.strftime("%FT%T%z"),
        "epoch_s": round(time.time(), 3),
        "event": "terminated",
        "pod_id": pod_id,
        "pod_name": pod_name,
        "verified_absent": verified_absent,
        "reason": reason,
    }
    _append_journal_entry(entry, journal_path)
    return entry


def is_pod_absent(api: Any, pod_id: str) -> bool:
    """Check if the pod is absent according to the API."""
    if hasattr(api, "pod"):
        try:
            status, pod_data = api.pod(pod_id)
            if status == 404:
                return True
            if status == 200:
                if pod_data is None:
                    return True
                if isinstance(pod_data, dict):
                    if pod_data.get("status") in ("TERMINATED", "DEAD") or not pod_data.get("id"):
                        return True
        except Exception:
            pass

    if hasattr(api, "pods"):
        try:
            status, pods = api.pods()
            if status in (200, 204):
                if isinstance(pods, dict):
                    pod_list = pods.get("pods", [])
                elif isinstance(pods, list):
                    pod_list = pods
                else:
                    pod_list = []
                if all(p.get("id") != pod_id for p in pod_list if isinstance(p, dict)):
                    return True
        except Exception:
            pass

    return False


def terminate_and_poll(
    api: Any,
    pod_id: str,
    pod_name: str = "",
    attempts: int = 12,
    delay_s: float = 2.0,
    journal_path: Path | None = None,
) -> bool:
    """Idempotently terminate a pod and poll until the API confirms absence."""
    if not pod_id:
        return True

    # 1. Initial delete call
    try:
        if hasattr(api, "delete"):
            api.delete(pod_id)
        elif hasattr(api, "call"):
            api.call("DELETE", f"/pods/{pod_id}")
    except Exception:
        pass

    # 2. Poll for absence, retrying delete if still present
    for attempt in range(attempts):
        if is_pod_absent(api, pod_id):
            record_terminated(pod_id, verified_absent=True, pod_name=pod_name, journal_path=journal_path)
            return True

        # Retry delete request on subsequent attempts
        try:
            if hasattr(api, "delete"):
                api.delete(pod_id)
            elif hasattr(api, "call"):
                api.call("DELETE", f"/pods/{pod_id}")
        except Exception:
            pass

        if attempt < attempts - 1 and delay_s > 0:
            time.sleep(delay_s)

    absent = is_pod_absent(api, pod_id)
    record_terminated(
        pod_id,
        verified_absent=absent,
        pod_name=pod_name,
        reason="attempts_exhausted" if not absent else "",
        journal_path=journal_path,
    )
    return absent


def read_journal_state(journal_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Parse journal entries and assemble current state per pod_name / pod_id."""
    p = journal_path or get_journal_path()
    if not p.is_file():
        return {}

    by_name: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            name = rec.get("pod_name")
            if not name:
                pid = rec.get("pod_id")
                if pid:
                    # Look up if an existing record has this pod_id
                    match = next((v for v in by_name.values() if v.get("pod_id") == pid), None)
                    if match:
                        name = match["pod_name"]
                    else:
                        name = f"unnamed-{pid}"
            if not name:
                continue

            state = by_name.setdefault(name, {
                "pod_name": name,
                "pod_id": None,
                "deadline_ts": None,
                "created_ts": None,
                "terminated": False,
                "verified_absent": False,
                "tool": "",
                "meta": {},
            })

            event = rec.get("event")
            if event == "intent":
                state["deadline_ts"] = rec.get("deadline_ts")
                state["tool"] = rec.get("tool") or state["tool"]
                state["meta"].update(rec.get("meta") or {})
            elif event == "created":
                state["pod_id"] = rec.get("pod_id") or state["pod_id"]
                if rec.get("deadline_ts") is not None:
                    state["deadline_ts"] = rec.get("deadline_ts")
                state["created_ts"] = rec.get("ts")
                state["tool"] = rec.get("tool") or state["tool"]
                state["meta"].update(rec.get("meta") or {})
            elif event == "terminated":
                if rec.get("pod_id"):
                    state["pod_id"] = rec.get("pod_id")
                if rec.get("verified_absent"):
                    state["terminated"] = True
                    state["verified_absent"] = True

    return by_name


def reap(
    api: Any = None,
    live: bool = False,
    journal_path: Path | None = None,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Lists journaled pods past deadline, and deletes them only with live=True."""
    now = time.time() if now_ts is None else now_ts
    journal_state = read_journal_state(journal_path)

    # If api is available, query live pods to resolve any missing pod_ids (e.g. create response lost)
    live_pods_by_name: dict[str, str] = {}
    live_pods_by_id: dict[str, dict[str, Any]] = {}
    if api is not None and hasattr(api, "pods"):
        try:
            status, pods_resp = api.pods()
            if status in (200, 204):
                pods_list = pods_resp.get("pods", []) if isinstance(pods_resp, dict) else pods_resp
                for p in pods_list:
                    if isinstance(p, dict) and p.get("id"):
                        live_pods_by_id[p["id"]] = p
                        if p.get("name"):
                            live_pods_by_name[p["name"]] = p["id"]
        except Exception:
            pass

    candidates: list[dict[str, Any]] = []

    for name, state in journal_state.items():
        if state["terminated"] and state["verified_absent"]:
            continue

        deadline = state.get("deadline_ts")
        if deadline is None:
            continue

        # If pod_id was missing in journal, check if live API found it by name
        pod_id = state.get("pod_id")
        if not pod_id and name in live_pods_by_name:
            pod_id = live_pods_by_name[name]
            state["pod_id"] = pod_id

        if now >= deadline:
            expired_by = now - deadline
            candidate = {
                "pod_name": name,
                "pod_id": pod_id,
                "deadline_ts": deadline,
                "expired_by_s": round(expired_by, 1),
                "tool": state.get("tool", ""),
                "action": "delete" if live else "dry_run_reap",
            }
            candidates.append(candidate)

    if not live:
        # Dry-run: report pods that would be reaped
        return candidates

    # Live reap: perform termination
    reaped: list[dict[str, Any]] = []
    for cand in candidates:
        pid = cand.get("pod_id")
        if not pid and api is not None:
            # Check one more time if live API has it
            pid = live_pods_by_name.get(cand["pod_name"])

        if pid and api is not None:
            success = terminate_and_poll(api, pid, pod_name=cand["pod_name"], journal_path=journal_path)
            cand["success"] = success
        else:
            cand["success"] = False
            cand["error"] = "no_pod_id_or_api"

        reaped.append(cand)

    return reaped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RunPod Pod Lifecycle tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    reap_parser = subparsers.add_parser("reap", help="Reap journaled pods past deadline")
    reap_parser.add_argument("--live", action="store_true", help="Actually delete pods (default is dry-run)")
    reap_parser.add_argument("--journal", type=Path, default=None, help="Override journal file path")

    args = parser.parse_args(argv)

    if args.command == "reap":
        journal_file = args.journal or get_journal_path()
        api = None
        if args.live:
            try:
                import community_watcher as cw
                if hasattr(cw, "KEY_FILE") and cw.KEY_FILE.exists():
                    api = cw.Api(cw.KEY_FILE.read_text().strip())
            except Exception:
                pass
        candidates = reap(api=api, live=args.live, journal_path=journal_file)
        mode = "LIVE" if args.live else "DRY-RUN"
        print(f"[{mode}] Found {len(candidates)} journaled pod(s) past deadline:")
        for c in candidates:
            status_str = f" Success: {c.get('success')}" if args.live else ""
            print(f"  - Name: {c['pod_name']} ID: {c.get('pod_id')} Expired: {c['expired_by_s']}s ago Tool: {c.get('tool')}{status_str}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
