"""Host-only regression checks; no real lock or device is accessed."""

import os
import unittest
from unittest import mock

from scripts import sc64_lock


class SessionPreflightTest(unittest.TestCase):
    def test_preflight_failure_releases_ownership(self):
        for failure in (sc64_lock.SC64DeviceError("preflight"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__), \
                 mock.patch.dict(os.environ, {}, clear=True), \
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
        with mock.patch.dict(os.environ, {}, clear=True), \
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
                 mock.patch.dict(os.environ, {}, clear=True), \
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
