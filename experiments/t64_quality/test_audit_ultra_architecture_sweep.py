"""Synthetic audit fixture verifies missing, malicious and clean training receipts."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.audit_ultra_architecture_sweep import (
    KNOWN_HOLDOUT, one_record, snapshot
)
from experiments.t64_quality.ultra_architecture_sweep import (
    DEFAULT_QUEUE, job_specs, sha
)


class AuditSeriesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.queue = json.loads(DEFAULT_QUEUE.read_text())
        self.spec = job_specs(self.queue, "canary", self.root)[0]
        self.p = self.root / ("canary_" + self.spec["name"])
        self.p.mkdir()
        self.persona_bytes = b"fake frozen persona"
        (self.p / "train_persona.bin").write_bytes(self.persona_bytes)
        args = {}
        v = self.spec["argv"]
        for i in range(len(v) - 1):
            if v[i].startswith("--") and not v[i + 1].startswith("--"):
                args[v[i][2:].replace("-", "_")] = v[i + 1]
        self.meta = {
            "arch_config": dict(self.spec["arch"]), "args": args,
            "footprint": {
                "rdram": {
                    "resident_weights_bytes": 1000,
                    "kv_bytes_ctx256": 2000,
                    "expert_double_buffer_bytes": 3000,
                    "core_stream_double_buffer_bytes": 0,
                },
                "cart_sdram_bytes": 50_000,
                "microsd": {"engram_bytes": 0},
                "pi_stream": {"bytes_per_token": 1000},
                "compute": {"est_tok_s_current_kernels": 1.1}
            }
        }
        self.progress = {
            "step": 48, "tokens_seen": self.spec["training_tokens"],
            "qat": True, "tok_s": 3000, "val_nll_fineweb": 3.1,
            "val_nll_tinystories": 2.5, "val_nll_instruct": 3.4,
        }
        (self.p / "run_meta.json").write_text(json.dumps(self.meta))
        (self.p / "progress.json").write_text(json.dumps(self.progress))
        (self.p / "final.pt").write_bytes(b"f")
        (self.p / "latest.pt").write_bytes(b"l")
        self.receipt = {
            "status": "FINISHED_EXIT_0", "exit_code": 0,
            "source_queue_sha256": sha(DEFAULT_QUEUE),
            "frozen_persona_sha256": sha(self.p / "train_persona.bin"),
            "job": self.spec, "private_only": True,
            "final.pt_sha256": sha(self.p / "final.pt"),
            "latest.pt_sha256": sha(self.p / "latest.pt"),
        }
        self.save()

    def save(self):
        (self.p / "training_launch_receipt.json").write_text(json.dumps(self.receipt))

    def audit(self):
        return one_record(self.root, self.spec, "canary",
                          sha(DEFAULT_QUEUE), sha(self.p / "train_persona.bin"),
                          verify_checkpoint_hash=True)

    def test_valid_completed_receipt_and_hardware_estimate(self):
        r = self.audit()
        self.assertTrue(r["verified"], r["issues"])
        self.assertEqual(r["state"], "COMPLETED")
        self.assertFalse(r["estimated_n64_hardware"]["native_n64_measurement"])
        self.assertEqual(r["estimated_n64_hardware"]["rdram_headroom_before_runtime_stack_buffers_bytes"],
                         8 * 1024 * 1024 - 6000)

    def test_falsified_frozen_persona_pin_fails(self):
        self.receipt["frozen_persona_sha256"] = "false"
        self.save()
        self.assertFalse(self.audit()["verified"])

    def test_architecture_drift_fails(self):
        self.meta["arch_config"]["loops"] = 4
        (self.p / "run_meta.json").write_text(json.dumps(self.meta))
        self.assertIn("active architecture mismatch: loops", self.audit()["issues"])

    def test_step_or_quantization_drift_fails(self):
        self.progress["qat"] = False
        (self.p / "progress.json").write_text(json.dumps(self.progress))
        self.assertIn("QAT not active at final step", self.audit()["issues"])

    def test_tampered_checkpoint_hash_fails(self):
        (self.p / "final.pt").write_bytes(b"changed")
        self.assertIn("checkpoint hash mismatch: final.pt", self.audit()["issues"])

    def test_nonexistent_sweep_never_claims_quality(self):
        with tempfile.TemporaryDirectory() as d:
            r = snapshot(Path(d), DEFAULT_QUEUE)
            self.assertEqual(r["number_completed_canaries"], 0)
            self.assertEqual(r["number_completed_pilots"], 0)
            self.assertFalse(r["quality_winner_certified"])
            self.assertIn("exact/partial overlaps", r["validation_warning"])


if __name__ == "__main__":
    unittest.main()
