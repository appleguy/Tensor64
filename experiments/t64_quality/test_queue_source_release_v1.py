"""Pure standard-library regression tests for the Tensor64 queue source contract.
Fixtures create synthetic releases under a local temporary directory; no CUDA,
queue state, Paperclip, Git checkout or network share is touched.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

ENV = ("T64_QUEUE_SOURCE_ROOT", "T64_QUEUE_SOURCE_COMMIT",
       "T64_QUEUE_SOURCE_RECEIPT_SHA256", "T64_QUEUE_SOURCE_FILES_SHA256")
COMMIT = "a" * 40


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class QueueSourceReleaseTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="t64_queue_source_")
        self.addCleanup(self.scratch.cleanup)
        self.top = Path(self.scratch.name)
        self.root = self.top / "release"
        self.codedir = self.root / "experiments" / "t64_quality"
        self.codedir.mkdir(parents=True)
        source = Path(__file__).parent / "queue_source_release_v1.py"
        if not source.is_file():
            # When run as a standalone test from a staging path, use PYTHONPATH.
            from experiments.t64_quality import queue_source_release_v1
            source = Path(queue_source_release_v1.__file__)
        shutil.copyfile(source, self.codedir / source.name)
        self.runner = self.codedir / "queue_english_facts_wrx80_v1.py"
        self.runner.write_text("# queue fixture\n", encoding="utf8")
        (self.codedir / "queue_english_facts_long_wrx80_v2.py").write_text("# long fixture\n", encoding="utf8")
        (self.codedir / "model.py").write_text("# model\n", encoding="utf8")
        for n in range(105):
            (self.root / f"fixture_{n:03}.txt").write_text(str(n), encoding="utf8")
        files = {
            p.relative_to(self.root).as_posix(): digest(p)
            for p in self.root.rglob("*") if p.is_file()
        }
        model = "experiments/t64_quality/model.py"
        receipt = {
            "commit": COMMIT, "release_path": str(self.root),
            "key_source_hashes": {model.replace("/", "\\"): files[model]},
        }
        (self.root / "SOURCE_RECEIPT.json").write_text(json.dumps(receipt), encoding="utf8")
        receipt_hash = digest(self.root / "SOURCE_RECEIPT.json")
        manifest = {"commit": COMMIT, "receipt_sha256": receipt_hash, "files": files}
        (self.root / "QUEUE_SOURCE_FILES_SHA256.json").write_text(json.dumps(manifest), encoding="utf8")
        self.pins = dict(zip(ENV, (str(self.root), COMMIT, receipt_hash,
                                   digest(self.root / "QUEUE_SOURCE_FILES_SHA256.json"))))
        spec = importlib.util.spec_from_file_location("t64_test_release_helper",
            str(self.codedir / "queue_source_release_v1.py"))
        self.helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.helper)

    def binding(self, env=None, runner=None):
        with patch.dict(os.environ, self.pins if env is None else env, clear=True):
            return self.helper.bind_queue_source(runner or self.runner, self.top / "legacy")

    def test_valid_full_release(self):
        root, binding = self.binding()
        self.assertEqual(root, self.root)
        self.assertEqual(self.helper.verify_bound_source(binding, full=True)["manifest_file_count"], 109)

    def test_legacy_default_when_all_pins_absent(self):
        root, binding = self.binding(env={})
        self.assertEqual(root, self.top / "legacy")
        self.assertIsNone(binding)

    def test_missing_any_pin_fails(self):
        for name in ENV:
            with self.subTest(name=name):
                env = dict(self.pins); del env[name]
                with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                    self.binding(env=env)

    def test_wrong_receipt_fails(self):
        env = dict(self.pins); env[ENV[2]] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "pin mismatch"):
            self.binding(env)

    def test_wrong_file_manifest_fails(self):
        env = dict(self.pins); env[ENV[3]] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "pin mismatch"):
            self.binding(env)

    def test_invalid_commit_pin_fails(self):
        env = dict(self.pins); env[ENV[1]] = "not-a-sha"
        with self.assertRaisesRegex(RuntimeError, "pin format"):
            self.binding(env)

    def test_wrong_runner_checkout_fails(self):
        outsider = self.top / "other" / "experiments" / "t64_quality" / self.runner.name
        outsider.parent.mkdir(parents=True)
        outsider.write_bytes(self.runner.read_bytes())
        with self.assertRaisesRegex(RuntimeError, "different checkout"):
            self.binding(runner=outsider)

    def test_mutated_key_file_fails(self):
        model = self.codedir / "model.py"
        model.write_text("# altered", encoding="utf8")
        with self.assertRaisesRegex(RuntimeError, "key file checksum changed"):
            self.binding()

    def test_mutated_unselected_file_fails_full(self):
        _, binding = self.binding()
        (self.root / "fixture_100.txt").write_text("altered", encoding="utf8")
        with self.assertRaisesRegex(RuntimeError, "file checksum changed"):
            self.helper.verify_bound_source(binding, full=True)

    def test_helper_checksum_mismatch_fails(self):
        source = self.codedir / "queue_source_release_v1.py"
        source.write_bytes(source.read_bytes() + b"\n# modified\n")
        with self.assertRaisesRegex(RuntimeError, "queue implementation changed"):
            self.binding()

    def test_replaced_runner_checksum_fails(self):
        self.runner.write_text("# different runner\n", encoding="utf8")
        with self.assertRaisesRegex(RuntimeError, "queue implementation changed"):
            self.binding()


if __name__ == "__main__":
    unittest.main()
