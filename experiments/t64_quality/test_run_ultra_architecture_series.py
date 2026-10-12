"""Create-only series journal and MoE routing-selection tests."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.run_ultra_architecture_series import (
    MOE_CHOICES, finished_successfully, select_moe_candidate, run_sequence
)
from experiments.t64_quality.ultra_architecture_sweep import sha


class SeriesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.journal = self.root / "series.jsonl"

    def add_arm(self, arm, *, drop, balance):
        d = self.root / ("canary_" + arm)
        d.mkdir()
        (d / "final.pt").write_bytes(b"frozen")
        (d / "latest.pt").write_bytes(b"latest")
        (d / "progress.json").write_text(json.dumps({
            "expert_drop_frac": drop, "router_balance": balance
        }))
        (d / "training_launch_receipt.json").write_text(json.dumps({
            "status": "FINISHED_EXIT_0", "exit_code": 0,
            "final.pt_sha256": sha(d / "final.pt"),
        }))

    def test_selects_lowest_drop_then_load_balance(self):
        self.add_arm(MOE_CHOICES[0], drop=.30, balance=1.03)
        self.add_arm(MOE_CHOICES[1], drop=.06, balance=1.12)
        self.add_arm(MOE_CHOICES[2], drop=.06, balance=1.02)
        name, ranked = select_moe_candidate(self.root)
        self.assertEqual(name, MOE_CHOICES[2])
        self.assertEqual(len(ranked), 3)

    def test_missing_or_bad_receipt_not_admitted(self):
        self.add_arm(MOE_CHOICES[0], drop=.2, balance=1.1)
        self.assertTrue(finished_successfully(self.root, "canary", MOE_CHOICES[0]))
        p = self.root / ("canary_" + MOE_CHOICES[0]) / "final.pt"
        p.write_bytes(b"tampered")
        self.assertFalse(finished_successfully(self.root, "canary", MOE_CHOICES[0]))
        self.assertEqual(select_moe_candidate(self.root), (None, []))

    def test_journal_never_overwritten(self):
        self.journal.write_text("owner data")
        with self.assertRaisesRegex(RuntimeError, "create-only"):
            run_sequence(self.root, self.journal, pilots=True)
        self.assertEqual(self.journal.read_text(), "owner data")


if __name__ == "__main__":
    unittest.main()
