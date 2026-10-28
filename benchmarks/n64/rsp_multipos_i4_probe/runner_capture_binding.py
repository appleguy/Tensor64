"""Bind an offline capture artifact to its SC64 runner session receipt."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re


SESSION_ID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
SHA256_RE = re.compile(r"[0-9a-f]{64}")
SESSION_HEADER_PREFIX = b"T64RUNNER,SESSION,id="


def validate_runner_capture_binding(capture: Path | bytes, run: dict) -> bytes:
    """Return the capture bytes only when their session marker and receipt agree."""
    session_id = run.get("runner_session_id")
    if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("runner run.json has no valid UUIDv4 runner_session_id")
    marker_id = run.get("capture_marker_uuid")
    if marker_id is not None and marker_id != session_id:
        raise ValueError("runner capture_marker_uuid differs from runner_session_id")

    capture_sha256 = run.get("capture_sha256")
    if not isinstance(capture_sha256, str) or not SHA256_RE.fullmatch(capture_sha256):
        raise ValueError("runner run.json has no valid capture_sha256")
    capture_size = run.get("capture_size_bytes")
    if type(capture_size) is not int or capture_size <= 0:
        raise ValueError("runner run.json has no valid capture_size_bytes")

    if isinstance(capture, bytes):
        raw = capture
    else:
        try:
            raw = capture.read_bytes()
        except OSError as exc:
            raise ValueError(f"cannot read runner capture: {exc}") from exc
    lines = raw.splitlines()
    expected_header = SESSION_HEADER_PREFIX + session_id.encode("ascii")
    if not lines or lines[0] != expected_header:
        raise ValueError("capture runner session id does not match runner run.json")
    if sum(line.startswith(SESSION_HEADER_PREFIX) for line in lines) != 1:
        raise ValueError("capture must contain exactly one runner session header")
    if len(raw) != capture_size:
        raise ValueError("capture byte length differs from runner run.json")
    if hashlib.sha256(raw).hexdigest() != capture_sha256:
        raise ValueError("capture SHA-256 differs from runner run.json")
    return raw


def start_marker_bound_capture(run: dict, capture_stream, persist_run_json,
                               start_listener, *, fsync=os.fsync):
    """Persist one UUID and its fsynced raw marker before starting a listener."""
    session_id = run.get("runner_session_id")
    if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("runner run.json has no valid lowercase UUIDv4 runner_session_id")
    marker_id = run.get("capture_marker_uuid")
    if marker_id not in (None, "", session_id):
        raise ValueError("runner capture_marker_uuid differs from runner_session_id")

    run["capture_marker_uuid"] = session_id
    capture_stream.write(SESSION_HEADER_PREFIX + session_id.encode("ascii") + b"\n")
    capture_stream.flush()
    fsync(capture_stream.fileno())
    persist_run_json(run)
    return start_listener()
