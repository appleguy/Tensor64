"""Checkpoint runner contract on invented updates with no accelerator."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from workflow import checkpoint_runner as runner


NEXT = ("a"*40, "c"*64, "a"*40, runner.BASE[3], "a"*40, runner.BASE[5])


class Runner(unittest.TestCase):
    def test_release_alert_failure_and_clear(self):
        with patch.object(runner, 'ALERT_DIR', self.root), patch.dict(os.environ, SLURM_JOB_ID='123'):
            runner.release_alert(True)
            target = self.root / 't64-release-check-123.prom'
            self.assertIn('t64_checkpoint_release_check_failed{slurm_job="123"} 1\n', target.read_text())
            self.assertEqual(target.stat().st_mode & 0o777, 0o644)
            runner.release_alert(False)
            self.assertFalse(target.exists())

    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="synthetic-t1-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint(6144)

    def checkpoint(self, step):
        (self.root / f"step-{step:06d}.pt").write_bytes(b"invented")
        (self.root / f"held-{step:06d}.json").write_text(json.dumps(dict(step=step)))

    def test_newest_on_start(self):
        with patch.object(runner, "latest", return_value=NEXT), patch.object(
                runner, "train", return_value=0) as train:
            self.assertEqual(runner.supervise(self.root, 6144, 8192, runner.BASE), 0)
            self.assertEqual(train.call_args.args[3], NEXT)
            self.assertEqual(train.call_count, 1)

    def test_broken_or_mixed_result_keeps_pins(self):
        for bad in (b"", b"no release", " ".join(NEXT[:2]+runner.BASE[2:]).encode()):
            with patch.object(subprocess, "check_output", return_value=bad):
                self.assertEqual(runner.latest(runner.BASE), runner.BASE)
        with patch.object(subprocess, "check_output", side_effect=subprocess.TimeoutExpired("ssh", 18)):
            self.assertEqual(runner.latest(runner.BASE), runner.BASE)

    def test_bare_75_does_not_restart(self):
        with patch.object(runner, "latest", return_value=runner.BASE), patch.object(
                runner, "train", return_value=75) as train:
            with self.assertRaises(FileNotFoundError):
                runner.supervise(self.root, 6144, 8192, runner.BASE)
            self.assertEqual(train.call_count, 1)

    def test_single_writer(self):
        with (self.root / "managed-training.lock").open("a") as held:
            runner.fcntl.flock(held, runner.fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                runner.supervise(self.root, 6144, 8192, runner.BASE)

    def test_restart_only_at_durable_interior_step(self):
        events = []

        def train(root, start, stop, pins, marker, recover):
            events.append((start, stop, pins, recover))
            if start == 6656:
                return 0
            with patch.dict(os.environ, T1_PINS=" ".join(pins), T1_NEXT=str(marker),
                            T1_FROM=str(start), T1_TO=str(stop)), patch.object(
                    runner, "latest", return_value=NEXT), contextlib.redirect_stdout(io.StringIO()) as out:
                runner.check(6400)
                runner.check(8192)
                with self.assertRaises(FileNotFoundError):
                    runner.check(6656)
                self.assertFalse(marker.exists())
                self.assertEqual(out.getvalue(), "")
                self.checkpoint(6656)
                runner.check(6656)
                self.assertEqual(out.getvalue(), "upgrade")
            return 75

        with patch.object(runner, "latest", return_value=runner.BASE), patch.object(
                runner, "train", side_effect=train):
            self.assertEqual(runner.supervise(self.root, 6144, 8192, runner.BASE, True), 0)
        self.assertEqual(events, [(6144, 8192, runner.BASE, True), (6656, 8192, NEXT, False)])


if __name__ == "__main__":
    unittest.main()
