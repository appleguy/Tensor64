#!/usr/bin/env python3
"""No physical devices: mock SC64 lock/USB command boundaries."""
from __future__ import annotations
from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import run_console

ROOT = run_console.ROOT
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live
import sc64_lock


class FakeChild:
    """stdout is a regular file (a pipe would cap at 16 KiB; this probe's 108 sample lines are about 25 KiB)."""

    def __init__(self, lines):
        import tempfile
        self.stdout = tempfile.TemporaryFile("w+")
        self.stdout.write("".join(lines))
        self.stdout.flush()
        self.stdout.seek(0)

    def poll(self):
        return 0

    def close(self):
        self.stdout.close()


class SessionTests(unittest.TestCase):
    def test_default_dry_run_never_calls_hardware(self):
        with mock.patch.object(run_console, "run_physical", side_effect=AssertionError):
            capture = io.StringIO()
            with redirect_stdout(capture):
                rc = run_console.main([])
            self.assertEqual(rc, 0)
            self.assertIn("NO_SC64_ACCESS", capture.getvalue())

    def test_same_session_upload_capture_and_validate(self):
        text = Path(__file__).with_name("ares_run.log").read_text()
        samples = [x + "\n" for x in text.splitlines() if x.startswith("T64LSUM,")]
        events = []
        lock_active = [False]

        @contextmanager
        def fake_session(*args, **kwargs):
            lock_active[0] = True
            events.append("lock_start")
            try:
                yield type("Session", (), {"port": "mock-port"})()
            finally:
                events.append("lock_end")
                lock_active[0] = False

        def fake_deployer(port, args, timeout):
            self.assertTrue(lock_active[0])
            self.assertEqual(port, "mock-port")
            self.assertEqual(args[:3], ["upload", "--reboot", "--save-type"])
            events.append("upload")
            return subprocess.CompletedProcess([], 0, "", "")

        def fake_debug(port):
            self.assertTrue(lock_active[0])
            events.append("debug")
            return FakeChild(samples)

        def fake_terminate(child):
            self.assertTrue(lock_active[0])
            events.append("terminate_own_child")
            child.close()

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "console.log"
            with (
                mock.patch.object(sc64_live, "guard"),
                mock.patch.object(sc64_live, "choose_port", return_value="mock-port"),
                mock.patch.object(sc64_lock, "sc64_session", side_effect=fake_session),
                mock.patch.object(sc64_live, "deployer_cmd", side_effect=fake_deployer),
                mock.patch.object(sc64_live, "debug_process", side_effect=fake_debug),
                mock.patch.object(sc64_live, "terminate_child", side_effect=fake_terminate),
            ):
                result = run_console.run_physical(run_console.ROM, log, 4, 0)
            self.assertEqual(result["samples"], 108)
            self.assertIn("UNREVIEWED", result["evidence"])
            self.assertEqual(events, ["lock_start", "upload", "debug", "terminate_own_child", "lock_end"])
            self.assertTrue(log.with_suffix(".analysis.json").is_file())

    def test_in_repo_capture_rejected_before_hardware(self):
        with mock.patch.object(sc64_live, "guard", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                run_console.run_physical(run_console.ROM,
                                         run_console.HERE / "physical_lane_sum.log",
                                         4, 0)

    def test_failed_upload_never_opens_debug_and_releases_lock(self):
        events = []

        @contextmanager
        def fake_session(*args, **kwargs):
            events.append("lock_start")
            try:
                yield type("Session", (), {"port": "mock-port"})()
            finally:
                events.append("lock_end")

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(sc64_live, "guard"),
                mock.patch.object(sc64_live, "choose_port", return_value="mock-port"),
                mock.patch.object(sc64_lock, "sc64_session", side_effect=fake_session),
                mock.patch.object(sc64_live, "deployer_cmd",
                                  return_value=subprocess.CompletedProcess([], 1, "", "failed")),
                mock.patch.object(sc64_live, "debug_process", side_effect=AssertionError),
            ):
                with self.assertRaisesRegex(RuntimeError, "upload failed"):
                    run_console.run_physical(run_console.ROM, Path(tmp)/"x.log", 4, 0)
        self.assertEqual(events, ["lock_start", "lock_end"])


if __name__ == "__main__":
    unittest.main()
