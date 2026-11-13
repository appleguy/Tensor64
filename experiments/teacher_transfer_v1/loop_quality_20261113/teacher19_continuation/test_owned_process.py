import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
import time
import unittest
from unittest.mock import patch
import owned_process as o

class OwnedProcessTest(unittest.TestCase):
    def test_completion_and_nonzero_are_preserved(self):
        for code in (0, 7):
            rc = o.run_owned([sys.executable, '-c', 'raise SystemExit('+str(code)+')'],
                             deadline=time.monotonic()+5, cwd='/', env=os.environ.copy(), stdout=subprocess.DEVNULL)
            self.assertEqual(rc, code)

    def test_expired_deadline_never_spawns(self):
        with patch.object(o.subprocess, 'Popen') as spawn, self.assertRaises(o.DeadlineExpired):
            o.run_owned(['unused'], deadline=time.monotonic()-1, cwd='/', env={}, stdout=subprocess.DEVNULL)
        spawn.assert_not_called()

    def test_timeout_only_kills_owned_group(self):
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'], start_new_session=True)
        try:
            with self.assertRaises(o.DeadlineExpired):
                o.run_owned([sys.executable, '-c', 'import time; time.sleep(10)'],
                            deadline=time.monotonic()+0.15, cwd='/', env=os.environ.copy(), stdout=subprocess.DEVNULL)
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=3)

    def test_cancel_only_stops_owned_group(self):
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'], start_new_session=True)
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'cancel'
            timer = threading.Timer(.2, marker.touch)
            timer.start()
            try:
                with self.assertRaises(o.Cancelled):
                    o.run_owned([sys.executable, '-c', 'import time; time.sleep(10)'],
                                deadline=time.monotonic()+5, cwd='/', env=os.environ.copy(),
                                stdout=subprocess.DEVNULL, cancelled=marker.exists)
                self.assertIsNone(unrelated.poll())
            finally:
                timer.join()
                unrelated.terminate()
                unrelated.wait(timeout=3)

    def test_windows_fails_closed_before_spawn(self):
        with patch.object(o.os, 'name', 'nt'), patch.object(o.subprocess, 'Popen') as spawn:
            with self.assertRaises(NotImplementedError):
                o.run_owned(['unused'], deadline=time.monotonic()+5, cwd='/', env={}, stdout=subprocess.DEVNULL)
        spawn.assert_not_called()

    def test_precancel_never_spawns(self):
        with patch.object(o.subprocess, 'Popen') as spawn, self.assertRaises(o.Cancelled):
            o.run_owned(['unused'], deadline=time.monotonic()+5, cwd='/', env={},
                        stdout=subprocess.DEVNULL, cancelled=lambda: True)
        spawn.assert_not_called()

    def test_deadline_is_enforced_while_polling_cancel(self):
        with self.assertRaises(o.DeadlineExpired):
            o.run_owned([sys.executable, '-c', 'import time; time.sleep(10)'],
                        deadline=time.monotonic()+.15, cwd='/', env=os.environ.copy(),
                        stdout=subprocess.DEVNULL, cancelled=lambda: False)

    def test_same_deadline_prevents_later_start(self):
        deadline = time.monotonic()+0.15
        with self.assertRaises(o.DeadlineExpired):
            o.run_owned([sys.executable, '-c', 'import time; time.sleep(10)'], deadline=deadline,
                        cwd='/', env=os.environ.copy(), stdout=subprocess.DEVNULL)
        with patch.object(o.subprocess, 'Popen') as spawn, self.assertRaises(o.DeadlineExpired):
            o.run_owned(['unused'], deadline=deadline, cwd='/', env={}, stdout=subprocess.DEVNULL)
        spawn.assert_not_called()

if __name__ == '__main__':
    unittest.main()
