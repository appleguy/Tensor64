#!/usr/bin/env python3
"""Shared cross-process ownership lock for SummerCart64 operations."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
from pathlib import Path
from typing import TextIO

LOCK_PATH = Path(os.environ.get(
    "T64_SC64_LOCK_PATH", "/tmp/tensor64-sc64-supervisor.lock"
))


class SC64LockError(RuntimeError):
    """Raised when another process already owns the shared SC64 lock."""


def acquire_sc64_lock(action: str) -> TextIO:
    """Acquire the shared SC64 lock without waiting and record owner metadata."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fp = LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fp.seek(0)
        owner = fp.read().strip()
        fp.close()
        raise SC64LockError(
            "SC64 supervisor lock is held" + (f": {owner}" if owner else "")
        ) from exc
    fp.seek(0)
    fp.truncate()
    fp.write(json.dumps({
        "pid": os.getpid(),
        "action": action,
        "started": dt.datetime.now().astimezone().isoformat(),
    }))
    fp.flush()
    return fp


def release_sc64_lock(fp: TextIO) -> None:
    """Release the shared lock without unlinking its inode/path."""
    try:
        fp.seek(0)
        fp.truncate()
        fp.flush()
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    finally:
        fp.close()
