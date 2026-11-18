import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import t64_retention as tr


def _touch(path: Path, content: bytes = b"x", mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


class TestT64Retention(unittest.TestCase):
    def test_second_copy_local_dry_run_and_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "source"
            destination = root / "vault"
            _touch(source / "run_a" / "final.pt", b"final-checkpoint")
            _touch(source / "run_a" / "best-model.safetensors", b"best-checkpoint")
            _touch(source / "run_a" / "metrics.jsonl", b'{"loss":1}\n')
            _touch(source / "run_a" / "Best-older.PT", b"case-insensitive-best")
            _touch(source / "run_a" / "trace.LOG", b"case-insensitive-text")
            _touch(source / "models" / "excluded" / "final.pt", b"excluded")
            _touch(source / ".quarantine" / "old" / "run" / "final.pt", b"quarantined")
            _touch(source / "t64-kd-ce" / "manifest.json", b"excluded")
            _touch(source / "run_a" / "models" / "excluded.json", b"excluded")
            _touch(source / "run_a" / ".quarantine" / "final.pt", b"quarantined")
            _touch(source / "run_a" / "t64-kd-ce" / "manifest.json", b"excluded")

            excludes = {"models", "t64-kd-ce"}
            dry = tr.second_copy(source, destination, dry_run=True, exclude_names=excludes, source_host=None)
            self.assertFalse((destination / "run_a" / "final.pt").exists())
            self.assertFalse(dry.exceptions)
            copied = tr.second_copy(source, destination, exclude_names=excludes, source_host=None)

            self.assertEqual(copied.copied_files, 5)
            self.assertEqual(
                copied.copied_bytes,
                len(b"final-checkpoint")
                + len(b"best-checkpoint")
                + len(b'{"loss":1}\n')
                + len(b"case-insensitive-best")
                + len(b"case-insensitive-text"),
            )
            self.assertEqual(copied.verified_checkpoints, 3)
            self.assertFalse(copied.exceptions)
            self.assertTrue((destination / "run_a" / "metrics.jsonl").exists())
            self.assertTrue((destination / "run_a" / "Best-older.PT").exists())
            self.assertTrue((destination / "run_a" / "trace.LOG").exists())
            self.assertTrue((source / "run_a" / "final.pt").exists())
            self.assertFalse((destination / "models").exists())
            self.assertFalse((destination / ".quarantine").exists())
            self.assertFalse((destination / "t64-kd-ce").exists())
            self.assertFalse((destination / "run_a" / "models").exists())
            self.assertFalse((destination / "run_a" / ".quarantine").exists())
            self.assertFalse((destination / "run_a" / "t64-kd-ce").exists())

    def test_checkpoint_retention_and_quarantine_expiry(self):
        now = 1_800_000_000.0
        old = now - 4 * 86400.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "run_alpha"
            _touch(run / "final.pt", b"final", old)
            _touch(run / "best.pt", b"best", old)
            _touch(run / "metrics.jsonl", b"log", old)
            _touch(run / "ckpt_step_100.pt", b"100", old - 300)
            _touch(run / "ckpt_step_200.pt", b"200", old - 200)
            _touch(run / "ckpt_step_300.pt", b"300", old - 100)
            _touch(run / "ckpt_step_400.pt", b"400", old)

            # Dry run leaves files intact
            rep_dry = tr.process_root(root, dry_run=True, now=now)
            self.assertEqual(rep_dry.quarantined_files, 2)
            self.assertTrue((run / "ckpt_step_100.pt").exists())

            # Real run keeps final.pt, best.pt, metrics.jsonl, and 2 newest step ckpts (300, 400)
            rep = tr.process_root(root, dry_run=False, now=now)
            self.assertEqual(rep.quarantined_files, 2)
            self.assertTrue((run / "final.pt").exists())
            self.assertTrue((run / "best.pt").exists())
            self.assertTrue((run / "metrics.jsonl").exists())
            self.assertTrue((run / "ckpt_step_300.pt").exists())
            self.assertTrue((run / "ckpt_step_400.pt").exists())
            self.assertFalse((run / "ckpt_step_100.pt").exists())
            self.assertFalse((run / "ckpt_step_200.pt").exists())

            # Advance 8 days -> quarantine bucket deleted
            rep2 = tr.process_root(root, dry_run=False, now=now + 8 * 86400.0)
            self.assertEqual(rep2.deleted_files, 2)
            self.assertEqual(rep2.deleted_bytes, 6)

    def test_keep_file_and_active_run_skipped(self):
        now = 1_800_000_000.0
        old = now - 5 * 86400.0
        recent = now - 1 * 86400.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            keep_run = root / "run_keep"
            _touch(keep_run / "KEEP", b"", old)
            for i in range(4):
                _touch(keep_run / f"ckpt_step_{i}.pt", b"k", old - i)

            active_run = root / "run_active"
            for i in range(4):
                _touch(active_run / f"ckpt_step_{i}.pt", b"a", recent - i)

            rep = tr.process_root(root, dry_run=False, now=now)
            self.assertEqual(rep.quarantined_files, 0)
            self.assertEqual(rep.skipped_keep, 1)
            self.assertEqual(rep.skipped_active, 1)

    def test_finished_build_intermediates_quarantined_text_kept(self):
        now = 1_800_000_000.0
        old = now - 4 * 86400.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir = root / "build_done"
            _touch(bdir / "DONE", b"", old)
            _touch(bdir / "build.log", b"log", old)
            _touch(bdir / "shard.tmp", b"tmpdata", old)
            _touch(bdir / "tmp" / "scratch.bin", b"bin", old)
            _touch(bdir / "tmp" / "note.txt", b"txt", old)

            rep = tr.process_root(root, dry_run=False, now=now)
            self.assertEqual(rep.quarantined_files, 2)
            self.assertTrue((bdir / "build.log").exists())
            self.assertTrue((bdir / "tmp" / "note.txt").exists())
            self.assertFalse((bdir / "shard.tmp").exists())
            self.assertFalse((bdir / "tmp" / "scratch.bin").exists())

    def test_cli_dry_run(self):
        script = os.path.join(os.path.dirname(__file__), "t64_retention.py")
        with tempfile.TemporaryDirectory() as td:
            rc = subprocess.run(
                [sys.executable, script, "--roots", td, "--dry-run"],
                stdout=subprocess.DEVNULL,
            ).returncode
            self.assertEqual(rc, 0)

    def test_send_peer_mail_uses_stdin(self):
        rep = tr.RetentionReport(deleted_files=2, deleted_bytes=1234)
        with tempfile.NamedTemporaryFile() as tf:
            with mock.patch("t64_retention.subprocess.run") as run_mock:
                tr.send_peer_mail(rep, tf.name)
            run_mock.assert_called_once()
            args, kwargs = run_mock.call_args
            self.assertEqual(
                args[0],
                [tf.name, "send", "--fyi", "--role", "tensor64-lead", "--sender", "t64-retention"],
            )
            self.assertIn("freed=2 (1234 B)", kwargs["input"])
            self.assertTrue(kwargs["text"])

    def test_second_copy_notify_is_exception_only(self):
        with tempfile.NamedTemporaryFile() as tf:
            with mock.patch("t64_retention.subprocess.run") as run_mock:
                tr.send_peer_mail(tr.SecondCopyReport(), tf.name, label="t64-second-copy")
                run_mock.assert_not_called()
                report = tr.SecondCopyReport(exceptions=["SHA-256 mismatch run/final.pt"])
                tr.send_peer_mail(report, tf.name, label="t64-second-copy")
            run_mock.assert_called_once()
            args, kwargs = run_mock.call_args
            self.assertEqual(
                args[0],
                [tf.name, "send", "--fyi", "--role", "tensor64-lead", "--sender", "t64-retention"],
            )
            self.assertIn("t64-second-copy: exceptions=1", kwargs["input"])
            self.assertIn("SHA-256 mismatch run/final.pt", kwargs["input"])


if __name__ == "__main__":
    unittest.main()
