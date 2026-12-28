#!/usr/bin/env python3
"""Hardware-free tests for the central SummerCart64 console hold (b-fqvur.1).

The hold must stop every hardware path - including `--dry-run`, which reads the console - while
leaving file-backed offline work alone. Releases only happen through an owner-confirmed power
cycle, and concurrent admission still serialises after a release.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
os.environ["T64_SUPERVISOR_BIN"] = "/nonexistent/t64-test-no-supervisor"
os.environ.pop("T64_LEASE_PRIORITY", None)

import sc64_hold  # noqa: E402
import sc64_lock  # noqa: E402
import sc64_live  # noqa: E402
import sc64_physical_harness  # noqa: E402

REPO = SCRIPTS.parent
SD_ROWS = REPO / "benchmarks" / "n64" / "g3_champ16k_runtime_v1" / "sd_rows_card.py"


class ConsoleHoldTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.hold = self.temp / "hold.json"
        self.hold.write_text(json.dumps({"active": True, "reason": "owner pause"}))
        self._env = mock.patch.dict(os.environ, {"T64_SC64_HOLD_PATH": str(self.hold),
                                                  "T64_SC64_LOCK_PATH": str(self.temp / "sc64.lock")})
        self._env.start()
        self.addCleanup(self._env.stop)

    def released(self) -> None:
        sc64_hold.release_hold(power_cycle_confirmed=True, approver="Scott Goodson",
                               note="test fixture")

    # --- hold blocks every hardware path -------------------------------------------------
    def test_missing_record_reads_as_unheld(self) -> None:
        self.hold.unlink()
        st = sc64_hold.hold_state()
        self.assertFalse(st["active"])
        self.assertEqual(st["reason"], "no hold record")
        self.assertFalse(sc64_hold.console_hold_active())
        sc64_hold.require_console_hold("synthetic check")

    def test_junk_record_reads_as_held(self) -> None:
        self.hold.write_text("{")
        self.assertTrue(sc64_hold.console_hold_active())

    def test_hold_blocks_session_before_any_device_access(self) -> None:
        with mock.patch.object(sc64_lock, "check_sc64_device") as probe, \
             mock.patch.object(sc64_lock, "park_console") as park:
            with self.assertRaises(sc64_hold.SC64HoldError):
                with sc64_lock.sc64_session("held"):
                    pass
            probe.assert_not_called()
            park.assert_not_called()

    def test_hold_blocks_serial_port_and_preflight(self) -> None:
        with self.assertRaises(sc64_hold.SC64HoldError):
            sc64_lock.sc64_serial_port()
        with self.assertRaises(sc64_hold.SC64HoldError):
            sc64_lock.check_sc64_device()

    def test_hold_blocks_direct_serial_and_deployer_paths_before_device_access(self) -> None:
        with self.assertRaises(sc64_hold.SC64HoldError):
            sc64_live.RawSC64Serial("/does/not/exist", 0.1)
        with self.assertRaises(sc64_hold.SC64HoldError):
            sc64_physical_harness.require_sc64_port_free()

    def test_dry_run_usb_mode_refuses_under_hold(self) -> None:
        cp = subprocess.run([sys.executable, str(SD_ROWS), "usb", "rows", "--dry-run"],
                            capture_output=True, text=True, timeout=120,
                            env={**os.environ, "T64_SC64_HOLD_PATH": str(self.hold)})
        self.assertNotEqual(cp.returncode, 0)
        out = cp.stdout + cp.stderr
        self.assertIn("console hold is active", out)
        self.assertIn("Offline alternatives", out)

    # --- release is owner-confirmed only -------------------------------------------------
    def test_release_requires_power_cycle_and_approver(self) -> None:
        with self.assertRaises(ValueError):
            sc64_hold.release_hold(power_cycle_confirmed=False, approver="Scott Goodson")
        with self.assertRaises(ValueError):
            sc64_hold.release_hold(power_cycle_confirmed=True, approver="  ")
        self.assertTrue(sc64_hold.console_hold_active(), "a refused release must not lift the hold")

    def test_release_records_audit_fields_and_can_be_reasserted(self) -> None:
        self.released()
        st = sc64_hold.hold_state()
        self.assertFalse(st["active"])
        self.assertEqual(st["released_by"], "Scott Goodson")
        self.assertIn("released_at", st)
        sc64_hold.set_hold(reason="owner pause")
        self.assertTrue(sc64_hold.console_hold_active())

    # --- released hold: hardware paths work again ----------------------------------------
    def test_released_hold_allows_session(self) -> None:
        self.released()
        with mock.patch.object(sc64_lock, "check_sc64_device", return_value="/dev/cu.fixture"), \
             mock.patch.object(sc64_lock, "teardown_console") as teardown:
            with sc64_lock.sc64_session("released", preflight_ping=False, teardown_reboot=False) as sess:
                self.assertEqual(sess.port, "/dev/cu.fixture")
            teardown.assert_not_called()

    def test_concurrent_admission_still_serialises_after_release(self) -> None:
        self.released()
        events: list[tuple[str, float]] = []
        state = {"inside": 0, "max": 0}
        lock = threading.Lock()

        def enter(name: str) -> None:
            with sc64_lock.sc64_session(name, preflight_ping=False, teardown_reboot=False,
                                        hold_timeout=0):
                with lock:
                    state["inside"] += 1
                    state["max"] = max(state["max"], state["inside"])
                    events.append(("enter", time.monotonic()))
                time.sleep(0.25)
                with lock:
                    state["inside"] -= 1
                    events.append(("exit", time.monotonic()))

        threads = [threading.Thread(target=enter, args=(f"conc-{i}",)) for i in range(2)]
        with mock.patch.object(sc64_lock, "check_sc64_device", return_value="/dev/cu.fixture"):
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
        self.assertEqual(len(events), 4)
        self.assertEqual(state["max"], 1, "two sessions must never be inside the console at once")
        enters = sorted(t for kind, t in events if kind == "enter")
        exits = sorted(t for kind, t in events if kind == "exit")
        self.assertLess(exits[0], enters[1], "second session entered before the first left")

    # --- structural proof that new entry points cannot skip the gate ----------------------
    def test_every_entry_point_routes_through_the_guard(self) -> None:
        src = (SCRIPTS / "sc64_lock.py").read_text()
        session_body = src.split("def sc64_session(", 1)[1].split("\n    global ", 1)[1]
        self.assertIn("require_console_hold(", session_body)
        for fn in ("def sc64_serial_port(", "def check_sc64_device("):
            body = src.split(fn, 1)[1].split("\ndef ", 1)[0]
            self.assertIn("require_console_hold(", body, f"{fn} must gate hardware")
        live = (SCRIPTS / "sc64_live.py").read_text()
        raw_body = live.split("class RawSC64Serial:", 1)[1].split("\n    def close(", 1)[0]
        self.assertIn("require_console_hold(", raw_body)
        harness = (SCRIPTS / "sc64_physical_harness.py").read_text()
        port_body = harness.split("def require_sc64_port_free(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("require_console_hold(", port_body)
        rows = SD_ROWS.read_text()
        self.assertIn("require_console_hold(", rows.split("if a.mode in ('usb'", 1)[1].split("sc64_session(", 1)[0])

    # --- CLI surface ----------------------------------------------------------------------
    def test_cli_status_exit_codes(self) -> None:
        env = {**os.environ, "T64_SC64_HOLD_PATH": str(self.hold)}
        held = subprocess.run([sys.executable, str(SCRIPTS / "sc64_hold.py"), "status"],
                              capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(held.returncode, 3)
        self.assertTrue(json.loads(held.stdout)["active"])
        self.released()
        free = subprocess.run([sys.executable, str(SCRIPTS / "sc64_hold.py"), "status"],
                              capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(free.returncode, 0)
        self.assertFalse(json.loads(free.stdout)["active"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
