"""Host-only regression checks; no real lock or device is accessed."""

import os
import hashlib
import tempfile
from pathlib import Path
import unittest
from unittest import mock

from scripts import sc64_lock
from t64_test_support import released_hold_env

# Hardware-free tests simulate an already-released console; keep the host's hold untouched.
RELEASED_HOLD = released_hold_env()


class SessionPreflightTest(unittest.TestCase):
    def test_fail_closed_park_failure_never_calls_fallback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            park = Path(temp_dir) / "park.z64"
            park.write_bytes(b"T64STATUS1")
            for outcome in (1, TimeoutError("upload"), KeyboardInterrupt()):
                with self.subTest(outcome=outcome), \
                 mock.patch.dict(os.environ, RELEASED_HOLD, clear=True), \
                 mock.patch.object(sc64_lock, "PARK_ROM", park), \
                 mock.patch.object(sc64_lock, "_park_digest",
                                   return_value=hashlib.sha256(park.read_bytes()).hexdigest()), \
                 mock.patch.object(sc64_lock, "patch_park_header", return_value=park.read_bytes()), \
                 mock.patch.object(sc64_lock, "_aux_reboot") as reboot, \
                 mock.patch.object(sc64_lock.subprocess, "run") as run:
                    if isinstance(outcome, BaseException):
                        run.side_effect = outcome
                    else:
                        run.return_value = mock.Mock(returncode=outcome, stderr="error", stdout="")
                    if isinstance(outcome, KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            sc64_lock.park_console("mock", allow_fallback=False)
                    else:
                        self.assertFalse(sc64_lock.park_console("mock", allow_fallback=False))
                    reboot.assert_not_called()

    def test_fail_closed_session_failure_releases_on_body_error_and_interrupt(self):
        for body_error in (None, RuntimeError("body"), KeyboardInterrupt()):
            with self.subTest(body_error=body_error), \
                 mock.patch.dict(os.environ, RELEASED_HOLD, clear=True), \
                 mock.patch.object(sc64_lock, "acquire_sc64_lock", return_value=object()) as acquire, \
                 mock.patch.object(sc64_lock, "release_sc64_lock") as release, \
                 mock.patch.object(sc64_lock, "check_sc64_device", return_value="mock"), \
                 mock.patch.object(sc64_lock, "park_console", return_value=False) as park:
                with self.assertRaises(sc64_lock.SC64DeviceError) as caught:
                    with sc64_lock.sc64_session("mock", hold_timeout=0,
                                                park_readback_path=Path("mock-dump"),
                                                fail_closed_teardown=True):
                        if body_error:
                            raise body_error
                self.assertIs(caught.exception.__context__, body_error)
                self.assertFalse(park.call_args.kwargs["allow_fallback"])
                release.assert_called_once_with(acquire.return_value)
                self.assertNotIn("T64_SC64_LOCK_HELD", os.environ)
                self.assertEqual(sc64_lock._active_session_depth, 0)

    def test_readback_mismatch_and_interrupted_teardown(self):
        with tempfile.TemporaryDirectory() as directory:
            rom = Path(directory) / "park.z64"
            dump = Path(directory) / "dump.z64"
            rom.write_bytes(b"pinned")
            def run(cmd, **kwargs):
                if "dump" in cmd:
                    dump.write_bytes(b"corrupt")
                return mock.Mock(returncode=0, stderr="", stdout="")
            with mock.patch.object(sc64_lock, "PARK_ROM", rom), \
                 mock.patch.object(sc64_lock, "_park_digest", return_value="a" * 64), \
                 mock.patch.object(sc64_lock.subprocess, "run", side_effect=run), \
                 mock.patch.object(sc64_lock, "_aux_reboot") as reboot:
                self.assertFalse(sc64_lock.park_console("mock", readback_path=dump,
                                                       allow_fallback=False))
                reboot.assert_not_called()
        with mock.patch.dict(os.environ, RELEASED_HOLD, clear=True), \
             mock.patch.object(sc64_lock, "acquire_sc64_lock", return_value=object()) as acquire, \
             mock.patch.object(sc64_lock, "release_sc64_lock") as release, \
             mock.patch.object(sc64_lock, "check_sc64_device", return_value="mock"), \
             mock.patch.object(sc64_lock, "park_console", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                with sc64_lock.sc64_session("mock", hold_timeout=0,
                                            park_readback_path=Path("dump"),
                                            fail_closed_teardown=True):
                    pass
            release.assert_called_once_with(acquire.return_value)
            self.assertNotIn("T64_SC64_SESSION_ACTIVE", os.environ)
            self.assertIsNone(sc64_lock._active_session_obj)

    def test_fail_closed_requires_outer_session_and_readback(self):
        with self.assertRaises(ValueError):
            with sc64_lock.sc64_session("mock", fail_closed_teardown=True):
                pass
        with mock.patch.object(sc64_lock, "_active_session_depth", 1), \
             mock.patch.object(sc64_lock, "_active_session_obj", object()):
            with self.assertRaises(sc64_lock.SC64LockError):
                with sc64_lock.sc64_session("mock", park_readback_path=Path("dump"),
                                            fail_closed_teardown=True):
                    pass

    def test_preflight_failure_releases_ownership(self):
        for failure in (sc64_lock.SC64DeviceError("preflight"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__), \
                 mock.patch.dict(os.environ, RELEASED_HOLD, clear=True), \
                 mock.patch.object(sc64_lock, "acquire_sc64_lock", return_value=object()) as acquire, \
                 mock.patch.object(sc64_lock, "release_sc64_lock") as release, \
                 mock.patch.object(sc64_lock, "teardown_console") as teardown, \
                 mock.patch.object(sc64_lock, "check_sc64_device", side_effect=failure):
                with self.assertRaises(type(failure)):
                    with sc64_lock.sc64_session("mock"):
                        self.fail("preflight must fail before the body")
                release.assert_called_once_with(acquire.return_value)
                teardown.assert_not_called()
                self.assertNotIn("T64_SC64_LOCK_HELD", os.environ)
                self.assertNotIn("T64_SC64_SESSION_ACTIVE", os.environ)
                self.assertEqual(sc64_lock._active_session_depth, 0)
                self.assertIsNone(sc64_lock._active_session_obj)

    def test_session_construction_failure_releases_ownership(self):
        with mock.patch.dict(os.environ, RELEASED_HOLD, clear=True), \
             mock.patch.object(sc64_lock, "acquire_sc64_lock", return_value=object()) as acquire, \
             mock.patch.object(sc64_lock, "release_sc64_lock") as release, \
             mock.patch.object(sc64_lock, "check_sc64_device", return_value="mock-port"), \
             mock.patch.object(sc64_lock, "SC64Session", side_effect=RuntimeError("setup")):
            with self.assertRaisesRegex(RuntimeError, "setup"):
                with sc64_lock.sc64_session("mock"):
                    self.fail("construction must fail before the body")
            release.assert_called_once_with(acquire.return_value)
            self.assertNotIn("T64_SC64_LOCK_HELD", os.environ)
            self.assertNotIn("T64_SC64_SESSION_ACTIVE", os.environ)

    def test_later_setup_failures_release_and_restore(self):
        for failure_point in ("timer", "second_signal"):
            timer = mock.Mock()
            if failure_point == "timer":
                timer.start.side_effect = RuntimeError("timer start")
            calls = []

            def install(signum, handler):
                calls.append((signum, handler))
                if failure_point == "second_signal" and len(calls) == 2:
                    raise RuntimeError("signal install")

            with self.subTest(failure_point=failure_point), \
                 mock.patch.dict(os.environ, RELEASED_HOLD, clear=True), \
                 mock.patch.object(sc64_lock, "acquire_sc64_lock", return_value=object()) as acquire, \
                 mock.patch.object(sc64_lock, "release_sc64_lock") as release, \
                 mock.patch.object(sc64_lock, "check_sc64_device", return_value="mock-port"), \
                 mock.patch.object(sc64_lock, "teardown_console") as teardown, \
                 mock.patch.object(sc64_lock.threading, "Timer", return_value=timer), \
                 mock.patch.object(sc64_lock.signal, "getsignal", return_value="original"), \
                 mock.patch.object(sc64_lock.signal, "signal", side_effect=install):
                with self.assertRaises(RuntimeError):
                    with sc64_lock.sc64_session("mock"):
                        self.fail("initialization must fail before the body")
                timer.cancel.assert_called_once()
                release.assert_called_once_with(acquire.return_value)
                teardown.assert_not_called()
                self.assertNotIn("T64_SC64_LOCK_HELD", os.environ)
                self.assertNotIn("T64_SC64_SESSION_ACTIVE", os.environ)
                self.assertEqual(sc64_lock._active_session_depth, 0)
                self.assertIsNone(sc64_lock._active_session_obj)
                if failure_point == "second_signal":
                    self.assertEqual(calls[-1], (sc64_lock.signal.SIGINT, "original"))


if __name__ == "__main__":
    unittest.main()
