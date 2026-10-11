"""Offline tests for strict T64-CS queue final-artifact verification."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.t64_quality.verify_t64cs_job import (
    JobVerificationError, job_spec, verify_final,
)


class TestQueuedFinal(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.job = self.root / "11_test.cmd"
        self.job.write_text(
            f'python train_t64cs.py --save-dir "{self.run}" --steps 10 --batch-size 16 --grad-accum 2 --seq-len 256\n',
            encoding="utf-8",
        )

    def fill(self):
        meta = {"args": {"steps": "10"}}
        last = {
            "step": 10, "tokens_seen": 81920, "checkpoint": "final.pt",
            "val_nll_fineweb": 4.0, "val_nll_tinystories": 2.0,
            "val_nll_instruct": 3.0,
        }
        (self.run / "run_meta.json").write_text(json.dumps(meta))
        (self.run / "progress.json").write_text(json.dumps(last))
        (self.run / "progress.jsonl").write_text(json.dumps(last) + "\n")
        (self.run / "latest.pt").write_bytes(b"x" * 2048)
        (self.run / "final.pt").write_bytes(b"x" * 2048)

    def test_job_spec_preserves_gradient_accumulation(self):
        self.assertEqual(job_spec(self.job), (self.run, 10, 81920))

    def test_missing_checkpoint_is_not_success(self):
        self.fill()
        (self.run / "final.pt").unlink()
        with self.assertRaises(JobVerificationError):
            verify_final(self.job)

    def test_incomplete_progress_is_not_success(self):
        self.fill()
        (self.run / "progress.json").write_text('{"step": 9}')
        with self.assertRaises(JobVerificationError):
            verify_final(self.job)

    def test_missing_validation_is_not_success(self):
        self.fill()
        p = self.run / "progress.jsonl"
        row = json.loads(p.read_text())
        row.pop("val_nll_instruct")
        p.write_text(json.dumps(row) + "\n")
        with self.assertRaises(JobVerificationError):
            verify_final(self.job)

    def test_valid_checkpoint_evidence(self):
        self.fill()
        self.assertTrue(verify_final(self.job)["passed"])


if __name__ == "__main__":
    unittest.main()
