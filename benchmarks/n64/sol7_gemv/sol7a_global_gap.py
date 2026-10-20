#!/usr/bin/env python3
"""Fail-closed global SC64 cooldown gate for SOL7-only physical runners.

All agents use the same advisory SC64 lock file. Its mtime is changed when
the lock owner records acquisition AND when release truncates the owner
record, so the elapsed time since this mtime is a conservative admission
check for the most recent global session. This gate is in ADDITION to
sc64_session's exclusive flock, not a replacement for it.

Do not touch any SC64 port or AUX before this check passes. A different
agent can race between check and acquisition; sc64_session enforces
exclusion, and SOL7 must never bypass its queue. Other agents should
respect the same 60-second cooldown to ensure *global* compliance.
"""
from __future__ import annotations
from datetime import datetime, timezone
import os
from pathlib import Path
import time

MIN_GLOBAL_GAP_SECONDS = 60.0
DEFAULT_LOCK = Path("/tmp/tensor64-sc64-supervisor.lock")

def require_global_gap(*, lock_path: Path | None = None, now: float | None = None,
                       min_seconds: float = MIN_GLOBAL_GAP_SECONDS) -> dict:
    if min_seconds < MIN_GLOBAL_GAP_SECONDS:
        raise ValueError("Global SC64 cooldown must be at least 60 seconds")
    p = Path(lock_path) if lock_path is not None else Path(
        os.environ.get("T64_SC64_LOCK_PATH", str(DEFAULT_LOCK)))
    try:
        stamp = p.stat().st_mtime
    except OSError as e:
        raise RuntimeError(f"Global SC64 lock metadata unavailable; no hardware access: {p}") from e
    current = time.time() if now is None else now
    elapsed = current-stamp
    if elapsed < min_seconds:
        raise RuntimeError(
            f"SC64 GLOBAL COOLDOWN: {elapsed:.3f}s since lock metadata update; "
            f"requires >= {min_seconds:.1f}s. No hardware session attempted."
        )
    return {"lock_path":str(p), "global_last_lock_update_utc":
            datetime.fromtimestamp(stamp,timezone.utc).isoformat(),
            "gap_at_admission_seconds":round(elapsed,3), "minimum_seconds":min_seconds}
