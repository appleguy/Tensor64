#!/usr/bin/env python3
"""Private asset gate regression tests; synthetic temporary Git repositories only."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("private_guard", Path(__file__).with_name("private_asset_guard.py"))
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

class PrivacyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "synthetic@example.test")
        self.git("config", "user.name", "Synthetic Test")
        (self.root / "baseline.txt").write_text("baseline")
        self.git("add", "baseline.txt")
        self.git("commit", "-qm", "baseline")
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def put(self, path, text="synthetic only"):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        return target

    def test_staged_private_capture_denied(self):
        self.put("benchmarks/n64/results/physical-sc64/new/telemetry.sav")
        self.git("add", "-f", "benchmarks/n64/results/physical-sc64/new/telemetry.sav")
        self.assertEqual(len(guard.verify_staged(self.root)), 1)

    def test_staged_private_reference_denied(self):
        self.put("n64-reference/private/manual.pdf")
        self.git("add", "n64-reference/private/manual.pdf")
        self.assertTrue(guard.verify_staged(self.root))

    def test_public_code_allowed(self):
        self.put("scripts/benchmark.py")
        self.git("add", "scripts/benchmark.py")
        self.assertEqual(guard.verify_staged(self.root), [])

    def test_readme_is_private(self):
        self.put("benchmarks/n64/results/physical-sc64/README.md")
        self.git("add", "benchmarks/n64/results/physical-sc64/README.md")
        self.assertTrue(guard.verify_staged(self.root))

    def test_intermediate_commit_cannot_launder_private(self):
        path="codesign/results/private.bin"
        self.put(path)
        self.git("add", path)
        self.git("commit", "-qm", "accidental private commit")
        self.git("rm", "-q", path)
        self.git("commit", "-qm", "remove private file")
        head=self.git("rev-parse", "HEAD").strip()
        self.assertTrue(guard.verify_history(self.root, self.base, head))

    def test_full_history_detects_add_then_delete(self):
        path="codesign/results/ghost.bin"
        self.put(path)
        self.git("add", "-f", path)
        self.git("commit", "-qm", "private data")
        self.git("rm", "-q", path)
        self.git("commit", "-qm", "delete private data")
        self.assertTrue(guard.verify_full_history(self.root))

    def test_inventory_separates_tracked_and_untracked(self):
        self.put("codesign/results/tracked.bin")
        self.git("add", "-f", "codesign/results/tracked.bin")
        self.git("commit", "-qm", "tracked")
        self.put("codesign/results/untracked.bin")
        found=guard.inventory(self.root)["codesign"]
        self.assertEqual(found["tracked_files"], 1)
        self.assertEqual(found["other_files"], 1)

if __name__ == "__main__":
    unittest.main()
