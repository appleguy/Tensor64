"""Tests for the pre-listener Q6 marker and receipt identity boundary."""
from __future__ import annotations

import hashlib
import unittest

from runner_capture_binding import (
    SESSION_HEADER_PREFIX,
    start_marker_bound_capture,
    validate_runner_capture_binding,
)


SESSION_ID = "20000000-0000-4000-8000-000000000031"


class FakeStream:
    def __init__(self, events):
        self.events = events
        self.data = bytearray()

    def write(self, data):
        self.events.append("write-marker")
        self.data.extend(data)
        return len(data)

    def flush(self):
        self.events.append("flush-marker")

    def fileno(self):
        return 73


class RunnerCaptureBindingTests(unittest.TestCase):
    def test_marker_and_run_json_share_uuid_before_listener_starts(self):
        events = []
        stream = FakeStream(events)
        run = {"runner_session_id": SESSION_ID, "capture_marker_uuid": ""}
        persisted = []

        def persist_run_json(value):
            events.append("persist-run-json")
            persisted.append(dict(value))

        def start_listener():
            events.append("start-listener")
            return "fake-listener"

        result = start_marker_bound_capture(
            run, stream, persist_run_json, start_listener,
            fsync=lambda fd: events.append(("fsync-marker", fd)),
        )

        self.assertEqual(result, "fake-listener")
        self.assertEqual(bytes(stream.data), SESSION_HEADER_PREFIX + SESSION_ID.encode() + b"\n")
        self.assertEqual(run["runner_session_id"], run["capture_marker_uuid"])
        self.assertEqual(persisted[0]["runner_session_id"], persisted[0]["capture_marker_uuid"])
        self.assertEqual(events, ["write-marker", "flush-marker", ("fsync-marker", 73),
                                  "persist-run-json", "start-listener"])

    def test_preexisting_mismatched_marker_is_rejected_without_side_effects(self):
        events = []
        stream = FakeStream(events)
        run = {"runner_session_id": SESSION_ID,
               "capture_marker_uuid": "20000000-0000-4000-8000-000000000032"}
        with self.assertRaisesRegex(ValueError, "capture_marker_uuid differs"):
            start_marker_bound_capture(
                run, stream, lambda value: events.append("persist"),
                lambda: events.append("listener"),
                fsync=lambda fd: events.append("fsync"),
            )
        self.assertEqual(events, [])
        self.assertEqual(bytes(stream.data), b"")

    def test_offline_binding_rejects_receipt_marker_uuid_mismatch(self):
        raw = SESSION_HEADER_PREFIX + SESSION_ID.encode() + b"\nT64MPQ,START\n"
        run = {
            "runner_session_id": SESSION_ID,
            "capture_marker_uuid": "20000000-0000-4000-8000-000000000032",
            "capture_sha256": hashlib.sha256(raw).hexdigest(),
            "capture_size_bytes": len(raw),
        }
        with self.assertRaisesRegex(ValueError, "capture_marker_uuid differs"):
            validate_runner_capture_binding(raw, run)


if __name__ == "__main__":
    unittest.main()
