#!/usr/bin/env python3
"""Tests for sc64-run preflight, stale lock reclaim, transport retry, and canary."""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

CMD_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CMD_DIR))

# Import sc64-run module
import importlib.util
from importlib.machinery import SourceFileLoader
loader = SourceFileLoader("sc64_run", str(CMD_DIR / "sc64-run"))
spec = importlib.util.spec_from_loader("sc64_run", loader)
sc64_run = importlib.util.module_from_spec(spec)
loader.exec_module(sc64_run)
sys.modules["sc64_run"] = sc64_run


class MockHTTPHandler(http.server.BaseHTTPRequestHandler):
    routes: dict[str, tuple[int, bytes]] = {}
    request_counts: dict[str, int] = {}

    def log_message(self, format, *args):
        pass  # Suppress logging

    def do_GET(self):
        self.__class__.request_counts[self.path] = self.__class__.request_counts.get(self.path, 0) + 1
        handler = self.__class__.routes.get(self.path)
        if handler:
            status, body = handler
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


class Sc64RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.HTTPServer(("127.0.0.1", 0), MockHTTPHandler)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        MockHTTPHandler.routes.clear()
        MockHTTPHandler.request_counts.clear()

    def test_opencode_server_success(self):
        path = "/api/info"
        MockHTTPHandler.routes[path] = (200, b'{"version":"1.0"}')
        url = f"http://127.0.0.1:{self.port}{path}"
        ok, msg = sc64_run.check_opencode_server(url)
        self.assertTrue(ok)
        self.assertIsNone(msg)
        self.assertEqual(MockHTTPHandler.request_counts[path], 1)

    def test_opencode_server_down_transient(self):
        # Point to unused port
        url = "http://127.0.0.1:1"
        ok, msg = sc64_run.check_opencode_server(url)
        self.assertFalse(ok)
        self.assertIn("OpenCode server unreachable on 19595", msg)

    def test_opencode_server_retry_on_500(self):
        path = "/api/info"
        MockHTTPHandler.routes[path] = (500, b'{"error":"internal"}')
        url = f"http://127.0.0.1:{self.port}{path}"
        ok, msg = sc64_run.check_opencode_server(url)
        self.assertFalse(ok)
        # Should have attempted twice (initial + 1 retry)
        self.assertEqual(MockHTTPHandler.request_counts[path], 2)

    def test_sabi_slots_success_when_slot_free(self):
        path = "/slots"
        slots_json = [
            {"id": 0, "is_processing": True},
            {"id": 1, "is_processing": True},
            {"id": 2, "is_processing": False},  # Slot 2 is free!
            {"id": 3, "is_processing": True},
        ]
        MockHTTPHandler.routes[path] = (200, json.dumps(slots_json).encode("utf-8"))
        url = f"http://127.0.0.1:{self.port}{path}"
        ok, msg = sc64_run.check_sabi_slots(url)
        self.assertTrue(ok)
        self.assertIsNone(msg)

    def test_sabi_slots_failure_when_all_slots_1_to_3_busy(self):
        path = "/slots"
        slots_json = [
            {"id": 0, "is_processing": False},  # slot 0 free, but not in 1-3
            {"id": 1, "is_processing": True},
            {"id": 2, "is_processing": True},
            {"id": 3, "is_processing": True},
        ]
        MockHTTPHandler.routes[path] = (200, json.dumps(slots_json).encode("utf-8"))
        url = f"http://127.0.0.1:{self.port}{path}"
        ok, msg = sc64_run.check_sabi_slots(url)
        self.assertFalse(ok)
        self.assertIn("no Sabi lane slot free", msg)

    def test_sabi_slots_retry_on_503(self):
        path = "/slots"
        MockHTTPHandler.routes[path] = (503, b'{"error":"unavailable"}')
        url = f"http://127.0.0.1:{self.port}{path}"
        ok, msg = sc64_run.check_sabi_slots(url)
        self.assertFalse(ok)
        self.assertEqual(MockHTTPHandler.request_counts[path], 2)

    def test_sc64_lock_free_passes(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "test.lock"
            ok, msg = sc64_run.check_sc64_lock(lock)
            self.assertTrue(ok)
            self.assertIsNone(msg)

    def test_sc64_lock_held_by_active_pid(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "test.lock"
            # Lock the file with current PID
            lock.write_text(json.dumps({"pid": os.getpid(), "action": "test-holding"}))
            # Open and flock with another fd
            with lock.open("a+") as fp:
                import fcntl
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                ok, msg = sc64_run.check_sc64_lock(lock)
                self.assertFalse(ok)
                self.assertIn(f"SC64 lock held by active PID {os.getpid()}", msg)

    def test_sc64_lock_stale_pid_reclaimed(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "test.lock"
            # Use an impossible PID (e.g. 99999999) that is dead
            dead_pid = 99999999
            lock.write_text(json.dumps({"pid": dead_pid, "action": "stale-op"}))
            # Lock is not flock'd, or even if flock'd by child, PID is gone
            with mock.patch("sc64_run.is_pid_alive", return_value=False):
                ok, msg = sc64_run.check_sc64_lock(lock)
                self.assertTrue(ok)
                self.assertIsNone(msg)
                # Content should have been truncated/reclaimed
                self.assertEqual(lock.read_text(), "")

    def test_park_rom_exists_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            rom = Path(d) / "park.z64"
            ok, msg = sc64_run.check_park_rom(rom)
            self.assertFalse(ok)
            self.assertIn("park ROM file missing", msg)

            rom.write_bytes(b"parkrom")
            ok, msg = sc64_run.check_park_rom(rom)
            self.assertTrue(ok)
            self.assertIsNone(msg)

    def test_preflight_exit_2_on_config_missing(self):
        with tempfile.TemporaryDirectory() as d:
            missing_rom = Path(d) / "nonexistent.z64"
            with mock.patch.object(sc64_run, "PARK_ROM", missing_rom), \
                 mock.patch.object(sc64_run, "check_opencode_server", return_value=(True, None)), \
                 mock.patch.object(sc64_run, "check_sabi_slots", return_value=(True, None)), \
                 mock.patch.object(sc64_run, "check_sc64_lock", return_value=(True, None)):
                with self.assertRaises(SystemExit) as cm:
                    sc64_run.preflight()
                self.assertEqual(cm.exception.code, 2)

    def test_preflight_exit_75_on_transient_failure(self):
        with tempfile.TemporaryDirectory() as d:
            rom = Path(d) / "park.z64"
            rom.write_bytes(b"ok")
            with mock.patch.object(sc64_run, "PARK_ROM", rom), \
                 mock.patch.object(sc64_run, "check_opencode_server", return_value=(False, "server down")), \
                 mock.patch.object(sc64_run, "check_sabi_slots", return_value=(True, None)), \
                 mock.patch.object(sc64_run, "check_sc64_lock", return_value=(True, None)):
                with self.assertRaises(SystemExit) as cm:
                    sc64_run.preflight()
                self.assertEqual(cm.exception.code, 75)

    def test_dry_run_calls_check_build_without_console_lock(self):
        with mock.patch("subprocess.run") as mock_run, mock.patch("sc64_run.canary_service_checks", return_value=[]):
            mock_run.return_value = subprocess.CompletedProcess(
                ["python3", "sc64_run_g3_pilot.py", "--check-build"], 0, stdout="PASS", stderr=""
            )
            rc = sc64_run.run_dry_run()
            self.assertEqual(rc, 0)
            mock_run.assert_called_once()
            self.assertIn("--check-build", mock_run.call_args[0][0])

    def test_dry_run_failure_mails_lead(self):
        with mock.patch("subprocess.run") as mock_run, mock.patch("sc64_run.mail_failure") as mock_mail, \
                mock.patch("sc64_run.canary_service_checks", return_value=[]):
            mock_run.return_value = subprocess.CompletedProcess(
                ["python3", "sc64_run_g3_pilot.py", "--check-build"], 1, stdout="", stderr="verification failed"
            )
            rc = sc64_run.run_dry_run()
            self.assertEqual(rc, 1)
            mock_mail.assert_called_once()
            self.assertEqual(mock_mail.call_args[0][0], "tensor64-lead")
            self.assertIn("nightly canary failed", mock_mail.call_args[0][1])

    def test_dry_run_runs_service_checks_first(self):
        with mock.patch("subprocess.run") as mock_run, mock.patch("sc64_run.mail_failure") as mock_mail, \
                mock.patch("sc64_run.check_opencode_server", return_value=(False, "HTTP 401: Unauthorized")), \
                mock.patch("sc64_run.check_sabi_slots", return_value=(False, "no Sabi lane slot free (slots [1, 2, 3] busy) at x")), \
                mock.patch("sc64_run.check_park_rom", return_value=(True, None)):
            rc = sc64_run.run_dry_run()
        self.assertEqual(rc, 75)
        mock_run.assert_not_called()
        self.assertIn("401", mock_mail.call_args[0][1])
        self.assertNotIn("busy", mock_mail.call_args[0][1])

    def test_opencode_auth_header_reads_password_file(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("pw\n")
        with mock.patch.object(sc64_run, "OPENCODE_PASSWORD_FILE", Path(f.name)):
            self.assertEqual(sc64_run.opencode_auth_header(), {"Authorization": "Basic b3BlbmNvZGU6cHc="})
        os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
