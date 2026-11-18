#!/usr/bin/env python3
"""Hardware-free tests for shared SummerCart64 process ownership."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
# Console lock acquisition also takes the fleet lease (mac/sc64/console) through the supervisor.
# Tests exercise the flock only: a missing binary makes sc64_lock continue on flock and never
# touches the real lease (holder subprocesses inherit this).
os.environ["T64_SUPERVISOR_BIN"] = "/nonexistent/t64-test-no-supervisor"
os.environ.pop("T64_LEASE_PRIORITY", None)


class SharedSC64LockTests(unittest.TestCase):
    def test_park_rejects_template_changed_after_digest_check(self) -> None:
        import sc64_lock
        with tempfile.TemporaryDirectory() as temp:
            rom, pin = self._park_fixture(Path(temp))
            with mock.patch.object(sc64_lock, 'PARK_ROM', rom), \
                 mock.patch.object(sc64_lock, 'PARK_SHA256', pin), \
                 mock.patch.object(sc64_lock, '_park_digest', return_value='0' * 64), \
                 mock.patch.object(sc64_lock.subprocess, 'run') as run:
                self.assertFalse(sc64_lock.park_console('/dev/cu.test', allow_fallback=False))
                run.assert_not_called()

    def test_session_records_rom_and_failure_or_crash_for_teardown(self) -> None:
        import hashlib, sc64_lock
        with tempfile.TemporaryDirectory() as temp:
            rom = Path(temp) / 'test.z64'
            rom.write_bytes(b'ROM')
            for explicit in (None, 'CRASH'):
                with self.subTest(explicit=explicit), \
                     mock.patch.object(sc64_lock, 'acquire_sc64_lock', return_value=object()), \
                     mock.patch.object(sc64_lock, 'release_sc64_lock'), \
                     mock.patch.object(sc64_lock, 'check_sc64_device', return_value='port'), \
                     mock.patch.object(sc64_lock, 'teardown_console') as teardown:
                    with self.assertRaises(RuntimeError):
                        with sc64_lock.sc64_session('fixture', hold_timeout=0) as session:
                            session.record_rom(rom)
                            if explicit:
                                session.record_result(explicit)
                            raise RuntimeError('capture failed')
                    self.assertEqual(teardown.call_args.kwargs['last_run'],
                                     ('test', hashlib.sha256(b'ROM').hexdigest()[:8], explicit or 'FAIL'))

    def test_park_metadata_upload_and_readback_use_patched_copy(self) -> None:
        import hashlib, sc64_lock
        from t64_park_header import MAGIC, WIDTHS
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rom = root / "park.z64"
            template = b"T64STATUS1" + MAGIC + bytes(sum(WIDTHS))
            rom.write_bytes(template)
            pin = root / "current.sha256"
            pin.write_text(hashlib.sha256(template).hexdigest())
            readback = root / "readback.z64"
            uploaded = []
            def deployer(args, **kwargs):
                if args[3] == "upload":
                    uploaded.append(Path(args[-1]).read_bytes())
                else:
                    Path(args[-1]).write_bytes(uploaded[0])
                return subprocess.CompletedProcess(args, 0, "", "")
            with mock.patch.object(sc64_lock, "PARK_ROM", rom), \
                 mock.patch.object(sc64_lock, "PARK_SHA256", pin), \
                 mock.patch.object(sc64_lock.subprocess, "run", side_effect=deployer):
                self.assertTrue(sc64_lock.park_console("/dev/cu.test", readback_path=readback,
                                                      last_run=("example", "12345678", "OK")))
            self.assertEqual(rom.read_bytes(), template)
            self.assertIn(b"example\0", uploaded[0])
            self.assertIn(b"12345678\0OK\0", uploaded[0])
            self.assertEqual(readback.read_bytes(), uploaded[0])

    def _park_fixture(self, root: Path):
        import hashlib
        from t64_park_header import MAGIC, WIDTHS
        rom = root / "park.z64"
        rom.write_bytes(b"park-rom-fixture T64STATUS1" + MAGIC + bytes(sum(WIDTHS)))
        pin = root / "current.sha256"
        pin.write_text(hashlib.sha256(rom.read_bytes()).hexdigest() + "  current.z64\n")
        return rom, pin

    def test_teardown_uploads_pinned_park_rom(self) -> None:
        import importlib, sc64_lock
        importlib.reload(sc64_lock)
        with tempfile.TemporaryDirectory() as temp:
            rom, pin = self._park_fixture(Path(temp))
            uploaded = []
            with mock.patch.object(sc64_lock, "PARK_ROM", rom), \
                 mock.patch.object(sc64_lock, "PARK_SHA256", pin), \
                 mock.patch.object(sc64_lock.subprocess, "run", side_effect=lambda args, **kw: (uploaded.append(Path(args[-1]).read_bytes()) or subprocess.CompletedProcess([], 0, "", ""))) as run:
                self.assertTrue(sc64_lock.park_console("/dev/cu.usbserial-SC64TEST"))
            args, kwargs = run.call_args
            self.assertEqual(args[0][1:4], ["-p", "ftdi://s:0x0403:0x6014:SC64TEST", "upload"])
            self.assertEqual(args[0][4:6], ["--reboot", "--no-shadow"])
            self.assertNotEqual(args[0][6], str(rom))
            self.assertRegex(uploaded[0], rb'T64PARK1\d{6} \d{2}:\d{2}:\d{2}\x00--\x00')
            self.assertEqual(kwargs["timeout"], sc64_lock.PARK_UPLOAD_TIMEOUT)

    def test_park_without_reboot_ack_reports_power_cycle_not_parked(self) -> None:
        import contextlib, io, sc64_lock
        with tempfile.TemporaryDirectory() as temp:
            rom, pin = self._park_fixture(Path(temp))
            unacked = subprocess.CompletedProcess(
                [], 0, "Uploading ROM... done\nWarning: no response for [Reboot] AUX message\n", "")
            err = io.StringIO()
            with mock.patch.object(sc64_lock, "PARK_ROM", rom), \
                 mock.patch.object(sc64_lock, "PARK_SHA256", pin), \
                 mock.patch.object(sc64_lock.subprocess, "run", return_value=unacked), \
                 contextlib.redirect_stderr(err):
                self.assertFalse(sc64_lock.park_console("/dev/cu.usbserial-SC64TEST", allow_fallback=False))
        self.assertIn("park ROM loaded but console did not reboot (no AUX reply); power cycle needed",
                      err.getvalue())
        self.assertNotIn("parked console", err.getvalue())

    def test_teardown_can_require_and_verify_park_rom_readback(self) -> None:
        import hashlib, importlib, sc64_lock
        importlib.reload(sc64_lock)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rom, pin = self._park_fixture(root)
            readback = root / "park-readback.z64"
            calls = []
            uploaded = []

            def deployer(args, **kwargs):
                calls.append(args)
                if args[3] == "upload":
                    uploaded.append(Path(args[-1]).read_bytes())
                elif args[3] == "dump":
                    Path(args[-1]).write_bytes(uploaded[0])
                return subprocess.CompletedProcess(args, 0, "", "")

            with mock.patch.object(sc64_lock, "PARK_ROM", rom), \
                 mock.patch.object(sc64_lock, "PARK_SHA256", pin), \
                 mock.patch.object(sc64_lock.subprocess, "run", side_effect=deployer):
                self.assertTrue(sc64_lock.park_console(
                    "/dev/cu.usbserial-SC64TEST", readback_path=readback))

            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][3], "upload")
            self.assertEqual(calls[1][3], "dump")
            self.assertEqual(calls[1][-1], str(readback))
            self.assertEqual(hashlib.sha256(readback.read_bytes()).hexdigest(),
                             hashlib.sha256(uploaded[0]).hexdigest())

    def test_park_backend_falls_back_to_serial_uri_for_unknown_port_names(self) -> None:
        import importlib, sc64_lock
        importlib.reload(sc64_lock)
        self.assertEqual(sc64_lock._park_backend("/dev/tty.usbserial-SC64A9NQ69"), "ftdi://s:0x0403:0x6014:SC64A9NQ69")
        self.assertEqual(sc64_lock._park_backend("/dev/cu.test"), "serial:///dev/cu.test")
        self.assertEqual(sc64_lock._park_backend("/dev/cu.usbserial-"), "serial:///dev/cu.usbserial-")

    def test_teardown_falls_back_for_bad_park_artifact_or_upload(self) -> None:
        import importlib, sc64_lock
        importlib.reload(sc64_lock)
        with tempfile.TemporaryDirectory() as temp:
            rom, pin = self._park_fixture(Path(temp))
            bad_pin = Path(temp) / "bad.sha256"
            bad_pin.write_text("0" * 64 + "  current.z64\n")
            cases = [
                (Path(temp) / "missing.z64", pin, None),
                (rom, bad_pin, None),
                (rom, Path(temp) / "missing.sha256", None),
                (rom, pin, subprocess.CompletedProcess([], 1, "", "failed")),
                (rom, pin, subprocess.TimeoutExpired("sc64deployer", 8)),
            ]
            for park_rom, park_pin, deploy_result in cases:
                with self.subTest(rom=str(park_rom), pin=str(park_pin)):
                    with mock.patch.object(sc64_lock, "PARK_ROM", park_rom), \
                         mock.patch.object(sc64_lock, "PARK_SHA256", park_pin), \
                         mock.patch.object(sc64_lock, "_aux_reboot") as reboot:
                        if deploy_result is None:
                            with mock.patch.object(sc64_lock.subprocess, "run") as run:
                                self.assertFalse(sc64_lock.park_console("/dev/cu.test"))
                                run.assert_not_called()
                        else:
                            with mock.patch.object(sc64_lock.subprocess, "run", side_effect=deploy_result):
                                self.assertFalse(sc64_lock.park_console("/dev/cu.test"))
                        reboot.assert_called_once_with(port="/dev/cu.test", timeout=sc64_lock.AUX_REBOOT_TIMEOUT, log_result=False)

    def test_teardown_park_env_opt_out(self) -> None:
        import importlib, sc64_lock
        importlib.reload(sc64_lock)
        with tempfile.TemporaryDirectory() as temp:
            rom, pin = self._park_fixture(Path(temp))
            with mock.patch.object(sc64_lock, "PARK_ROM", rom), \
                 mock.patch.object(sc64_lock, "PARK_SHA256", pin), \
                 mock.patch.dict(os.environ, {"T64_SC64_TEARDOWN_PARK": "0"}), \
                 mock.patch.object(sc64_lock, "_aux_reboot") as reboot, \
                 mock.patch.object(sc64_lock.subprocess, "run") as run:
                self.assertFalse(sc64_lock.park_console("/dev/cu.test"))
                run.assert_not_called()
                reboot.assert_called_once()

    def _reload_with_lock(self, temp: str):
        import importlib, sc64_lock
        self._old_lock_env = os.environ.get("T64_SC64_LOCK_PATH")
        os.environ["T64_SC64_LOCK_PATH"] = str(Path(temp) / "sc64.lock")
        self.addCleanup(self._restore_lock_env)
        return importlib.reload(sc64_lock)

    def _restore_lock_env(self) -> None:
        import importlib, sc64_lock
        if self._old_lock_env is None:
            os.environ.pop("T64_SC64_LOCK_PATH", None)
        else:
            os.environ["T64_SC64_LOCK_PATH"] = self._old_lock_env
        importlib.reload(sc64_lock)

    def test_reservation_defers_waiting_acquirer_until_released(self) -> None:
        import threading
        with tempfile.TemporaryDirectory() as temp:
            sc64_lock = self._reload_with_lock(temp)
            sc64_lock.reserve_console("sol7", 5)
            threading.Timer(1.5, sc64_lock.release_reservation, args=("sol7",)).start()
            start = time.monotonic()
            fp = sc64_lock.acquire_sc64_lock("batch", wait_timeout=10.0)
            self.assertGreaterEqual(time.monotonic() - start, 1.4)
            sc64_lock.release_sc64_lock(fp)

    def test_reservation_wait_times_out_and_spares_one_shot_and_owner(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sc64_lock = self._reload_with_lock(temp)
            sc64_lock.reserve_console("sol7", 5)
            with self.assertRaisesRegex(sc64_lock.SC64LockError, "reservation by sol7"):
                sc64_lock.acquire_sc64_lock("batch", wait_timeout=1.5)
            sc64_lock.release_sc64_lock(sc64_lock.acquire_sc64_lock("one-shot", wait_timeout=0.0))
            with mock.patch.dict(os.environ, {"T64_SC64_RESERVATION_NAME": "sol7"}):
                sc64_lock.release_sc64_lock(sc64_lock.acquire_sc64_lock("owner", wait_timeout=5.0))

    def test_two_reservations_are_first_come_first_served(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sc64_lock = self._reload_with_lock(temp)
            sc64_lock.reserve_console("first", 5)
            time.sleep(0.01)
            sc64_lock.reserve_console("second", 5)
            with mock.patch.dict(os.environ, {"T64_SC64_RESERVATION_NAME": "first"}):  # older holder does not yield
                sc64_lock.release_sc64_lock(sc64_lock.acquire_sc64_lock("first", wait_timeout=1.0))
            with mock.patch.dict(os.environ, {"T64_SC64_RESERVATION_NAME": "second"}):  # newer holder waits its turn
                with self.assertRaisesRegex(sc64_lock.SC64LockError, "reservation by first"):
                    sc64_lock.acquire_sc64_lock("second", wait_timeout=1.0)
                sc64_lock.release_reservation("first")
                sc64_lock.release_sc64_lock(sc64_lock.acquire_sc64_lock("second", wait_timeout=1.0))
            with mock.patch.dict(os.environ, {"T64_SC64_RESERVATION_NAME": "unreserved"}):  # no reservation: yields to all
                with self.assertRaisesRegex(sc64_lock.SC64LockError, "reservation by second"):
                    sc64_lock.acquire_sc64_lock("late", wait_timeout=1.0)

    def test_expired_or_invalid_reservations_are_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sc64_lock = self._reload_with_lock(temp)
            sc64_lock.reserve_console("old", 5)
            path = sc64_lock.RESERVATION_DIR / "old.json"
            res = json.loads(path.read_text())
            res["expires"] = time.time() - 1
            path.write_text(json.dumps(res))
            (sc64_lock.RESERVATION_DIR / "junk.json").write_text("{")
            self.assertEqual(sc64_lock.live_reservations(), [])
            self.assertFalse(path.exists())
            for bad in ("", "a/b", "x" * 41):
                with self.assertRaises(ValueError):
                    sc64_lock.reserve_console(bad, 5)
            with self.assertRaises(ValueError):
                sc64_lock.reserve_console("ok", 61)

    def test_teardown_reboot_false_does_not_invoke_teardown(self) -> None:
        import importlib
        with tempfile.TemporaryDirectory() as temp:
            old = os.environ.get("T64_SC64_LOCK_PATH")
            os.environ["T64_SC64_LOCK_PATH"] = str(Path(temp) / "sc64.lock")
            try:
                import sc64_lock
                importlib.reload(sc64_lock)
                with mock.patch.object(sc64_lock, "check_sc64_device", return_value="/dev/cu.fixture"), \
                     mock.patch.object(sc64_lock, "teardown_console") as teardown:
                    with sc64_lock.sc64_session("fixture-no-teardown", preflight_ping=False,
                                                teardown_reboot=False):
                        pass
                    teardown.assert_not_called()
            finally:
                if old is None:
                    os.environ.pop("T64_SC64_LOCK_PATH", None)
                else:
                    os.environ["T64_SC64_LOCK_PATH"] = old

    def test_physical_harness_refuses_while_lock_is_owned(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            lock_path = Path(temp) / "sc64.lock"
            env = os.environ.copy()
            env["T64_SC64_LOCK_PATH"] = str(lock_path)
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys,time; "
                        f"sys.path.insert(0, {str(SCRIPTS)!r}); "
                        "from sc64_lock import acquire_sc64_lock; "
                        "lock=acquire_sc64_lock('fixture-holder'); "
                        "print('READY', flush=True); time.sleep(10)"
                    ),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(holder.stdout.readline().strip(), "READY")
                owner = json.loads(lock_path.read_text())
                self.assertEqual(owner["action"], "fixture-holder")

                blocked = subprocess.run(
                    [sys.executable, str(SCRIPTS / "sc64_physical_harness.py"),
                     "upload", "/does/not/matter.z64", "--no-ares-smoke"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(blocked.returncode, 2, blocked.stderr)
                self.assertIn("SC64 supervisor lock is held", blocked.stderr)
                self.assertIn("fixture-holder", blocked.stderr)

                aux_blocked = subprocess.run(
                    [sys.executable, str(SCRIPTS / "sc64_aux_control.py"), "ping"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(aux_blocked.returncode, 2, aux_blocked.stderr)
                self.assertIn("SC64 supervisor lock is held", aux_blocked.stderr)
                self.assertIn("fixture-holder", aux_blocked.stderr)
            finally:
                holder.terminate()
                try:
                    holder.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    holder.kill()
                    holder.communicate()

    def test_released_lock_can_be_reacquired_and_clears_owner(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            lock_path = Path(temp) / "sc64.lock"
            old = os.environ.get("T64_SC64_LOCK_PATH")
            os.environ["T64_SC64_LOCK_PATH"] = str(lock_path)
            try:
                import importlib
                import sc64_lock
                importlib.reload(sc64_lock)
                first = sc64_lock.acquire_sc64_lock("first")
                sc64_lock.release_sc64_lock(first)
                self.assertEqual(lock_path.read_text(), "")
                second = sc64_lock.acquire_sc64_lock("second")
                self.assertEqual(json.loads(lock_path.read_text())["action"], "second")
                sc64_lock.release_sc64_lock(second)
            finally:
                if old is None:
                    os.environ.pop("T64_SC64_LOCK_PATH", None)
                else:
                    os.environ["T64_SC64_LOCK_PATH"] = old

    def test_is_pid_alive(self) -> None:
        import sc64_lock
        self.assertTrue(sc64_lock.is_pid_alive(os.getpid()))
        self.assertFalse(sc64_lock.is_pid_alive(-1))
        self.assertFalse(sc64_lock.is_pid_alive(9999999))

    def test_bounded_wait_times_out_with_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            lock_path = Path(temp) / "sc64.lock"
            env = os.environ.copy()
            env["T64_SC64_LOCK_PATH"] = str(lock_path)
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys,time; "
                        f"sys.path.insert(0, {str(SCRIPTS)!r}); "
                        "from sc64_lock import acquire_sc64_lock; "
                        "lock=acquire_sc64_lock('fixture-holder'); "
                        "print('READY', flush=True); time.sleep(10)"
                    ),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            old = os.environ.get("T64_SC64_LOCK_PATH")
            try:
                self.assertEqual(holder.stdout.readline().strip(), "READY")
                import importlib, sc64_lock
                os.environ["T64_SC64_LOCK_PATH"] = str(lock_path)
                importlib.reload(sc64_lock)
                t0 = time.monotonic()
                with self.assertRaises(sc64_lock.SC64LockError) as ctx:
                    sc64_lock.acquire_sc64_lock("wait-caller", wait_timeout=1.5)
                elapsed = time.monotonic() - t0
                self.assertGreaterEqual(elapsed, 1.0)
                self.assertIn("Timed out after 1.5s", str(ctx.exception))
                self.assertIn("fixture-holder", str(ctx.exception))
            finally:
                if old is None:
                    os.environ.pop("T64_SC64_LOCK_PATH", None)
                else:
                    os.environ["T64_SC64_LOCK_PATH"] = old
                holder.terminate()
                try:
                    holder.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    holder.kill()
                    holder.communicate()

    def test_sc64_session_reentrancy_and_teardown(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            lock_path = Path(temp) / "sc64.lock"
            old = os.environ.get("T64_SC64_LOCK_PATH")
            os.environ["T64_SC64_LOCK_PATH"] = str(lock_path)
            try:
                import importlib, sc64_lock
                importlib.reload(sc64_lock)

                # Enter session with preflight_ping=False, teardown_reboot=False to test without hardware
                with sc64_lock.sc64_session("outer", preflight_ping=False, teardown_reboot=False) as s1:
                    self.assertEqual(json.loads(lock_path.read_text())["action"], "outer")
                    self.assertEqual(sc64_lock._active_session_depth, 1)

                    # Reentrant entry
                    with sc64_lock.sc64_session("nested", preflight_ping=False, teardown_reboot=False) as s2:
                        self.assertEqual(sc64_lock._active_session_depth, 2)
                        self.assertIs(s1, s2)

                    # After nested exit, depth should be 1 and lock still held
                    self.assertEqual(sc64_lock._active_session_depth, 1)

                # After outer exit, lock should be completely released and depth 0
                self.assertEqual(sc64_lock._active_session_depth, 0)
                self.assertEqual(lock_path.read_text(), "")
            finally:
                if old is None:
                    os.environ.pop("T64_SC64_LOCK_PATH", None)
                else:
                    os.environ["T64_SC64_LOCK_PATH"] = old

    def test_sc64_session_exception_releases_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            lock_path = Path(temp) / "sc64.lock"
            old = os.environ.get("T64_SC64_LOCK_PATH")
            os.environ["T64_SC64_LOCK_PATH"] = str(lock_path)
            try:
                import importlib, sc64_lock
                importlib.reload(sc64_lock)

                teardown_called = []
                def mock_teardown(port=None, timeout=3.0):
                    teardown_called.append(port)

                sc64_lock.teardown_console = mock_teardown

                with self.assertRaises(ValueError):
                    with sc64_lock.sc64_session("fail-op", preflight_ping=False, teardown_reboot=True):
                        self.assertEqual(json.loads(lock_path.read_text())["action"], "fail-op")
                        raise ValueError("intentional error")

                # Verify teardown was called, depth reset to 0, and lock released
                self.assertEqual(len(teardown_called), 1)
                self.assertEqual(sc64_lock._active_session_depth, 0)
                self.assertEqual(lock_path.read_text(), "")
            finally:
                if old is None:
                    os.environ.pop("T64_SC64_LOCK_PATH", None)
                else:
                    os.environ["T64_SC64_LOCK_PATH"] = old

    def test_sc64_console_reset_refuses_when_lock_held(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            lock_path = Path(temp) / "sc64.lock"
            env = os.environ.copy()
            env["T64_SC64_LOCK_PATH"] = str(lock_path)
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys,time; "
                        f"sys.path.insert(0, {str(SCRIPTS)!r}); "
                        "from sc64_lock import acquire_sc64_lock; "
                        "lock=acquire_sc64_lock('fixture-holder'); "
                        "print('READY', flush=True); time.sleep(10)"
                    ),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(holder.stdout.readline().strip(), "READY")
                cp = subprocess.run(
                    [sys.executable, str(SCRIPTS / "sc64_console_reset.py"), "--wait-timeout", "0.2"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(cp.returncode, 2)
                self.assertIn("Lock error", cp.stderr)
            finally:
                holder.terminate()
                try:
                    holder.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    holder.kill()
                    holder.communicate()


class ConsoleResetParkTests(unittest.TestCase):
    """sc64_console_reset.main() must reach park_console after a verified reboot (10-20 NameError regression)."""

    def test_reset_parks_after_verified_reboot(self) -> None:
        import contextlib
        import sc64_console_reset

        class FakeSession:
            port = "/dev/fake-sc64"
            def reboot(self, timeout):
                return True
            def identify(self, timeout):
                return "SCv2"

        @contextlib.contextmanager
        def fake_session(*args, **kwargs):
            yield FakeSession()

        parked = []
        with mock.patch.object(sc64_console_reset, "sc64_session", fake_session), \
                mock.patch.object(sc64_console_reset, "park_console", lambda port: parked.append(port)), \
                mock.patch.object(sys, "argv", ["sc64_console_reset.py", "--delay", "0", "-q"]), \
                mock.patch.dict(os.environ, {"T64_SC64_TEARDOWN_PARK": "1"}):
            rc = sc64_console_reset.main()
        self.assertEqual(rc, 0)
        self.assertEqual(parked, ["/dev/fake-sc64"])


if __name__ == "__main__":
    unittest.main()
