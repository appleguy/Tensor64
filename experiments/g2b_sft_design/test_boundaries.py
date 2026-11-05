import unittest
from dataclasses import asdict

from experiments.g2b_sft_design.boundaries import Boundaries
from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOS, EOT, IGNORE, USER
from experiments.t64_quality.lr_schedule import lr_at


class BoundariesTest(unittest.TestCase):
    def test_nominal_wsd_and_qat_boundary(self):
        total, branch, warmup = 22_900, 19_465, 100
        peak, floor = 0.002, 0.0002
        rate = lambda step: lr_at(step, total, warmup, peak, floor, "wsd", 0.15)
        boundaries = Boundaries()
        self.assertEqual(branch, int(total * 0.85))
        self.assertEqual(rate(branch - 1), peak)
        self.assertEqual(rate(branch), peak)
        self.assertLess(rate(branch + 1), peak)
        self.assertAlmostEqual(rate(total - 1), floor + (peak - floor) / 3435)
        self.assertAlmostEqual(rate(total), floor)  # endpoint is not an optimizer update
        self.assertFalse(boundaries.qat_enabled(branch - 1))
        self.assertTrue(boundaries.qat_enabled(branch))

    def test_unique_labels_first_boundary_and_resume(self):
        boundaries = Boundaries(branch_step=5, unique_target=10)
        self.assertEqual(boundaries.decisions(1, 9), ())
        decision = boundaries.decisions(2, 12)
        self.assertEqual(decision, ("unique_checkpoint",))
        boundaries.mark_saved(decision)
        resumed = Boundaries(**asdict(boundaries))
        self.assertEqual(resumed.decisions(3, 20), ())

    def test_branch_hold_and_zero_based_qat(self):
        boundaries = Boundaries()
        self.assertFalse(boundaries.qat_enabled(19_464))
        self.assertTrue(boundaries.qat_enabled(19_465))
        decision = boundaries.decisions(19_465, 5_000_002)
        self.assertEqual(decision, ("unique_checkpoint", "branch_checkpoint", "hold"))
        with self.assertRaisesRegex(RuntimeError, "passed"):
            boundaries.decisions(19_466, 5_000_002)
        boundaries.mark_saved(decision)
        self.assertEqual(boundaries.decisions(19_466, 5_000_002), ())

    def test_actual_unique_milestone_counts_labels_not_exposures(self):
        """Count 5M real synthetic labels; updates here are accounting only."""
        sha = "a" * 64
        ledger = ReplayLedger(sha)
        ledger.bind_phase("stable", sha)
        boundaries = Boundaries()
        # Each complete answer has 249 assistant tokens and one final EOS.
        inputs = [BOS, USER, 10, EOT, ASSISTANT] + [11] * 249
        labels = [IGNORE] * 4 + [11] * 249 + [EOS]
        def consume(record_id):
            ledger.consume_chat(phase="stable", record_id=record_id, source_id="synthetic",
                                role="TRAIN", inputs=inputs, labels=labels)

        # Repeats add supervised exposure but not new accepted label identities.
        for index in range(20_001):
            consume(f"r{index}")
            if index < 100:
                consume(f"r{index}")
            if index == 19_999:
                self.assertEqual(ledger.unique_chat_labels, 5_000_000)
                self.assertFalse(boundaries.milestone_saved)  # still inside update 20
            if ((index + 1) % 1000 == 0 and index < 19_000) or index == 20_000:
                step = 20 if index == 20_000 else (index + 1) // 1000
                decisions = boundaries.decisions(step, ledger.unique_chat_labels)
                if step < 20:
                    self.assertEqual(decisions, ())
                else:
                    self.assertEqual(decisions, ("unique_checkpoint",))
                    self.assertEqual(ledger.unique_chat_labels, 5_000_250)
                    self.assertEqual(ledger.counts["stable"]["chat"], 5_025_250)
                    boundaries.mark_saved(decisions)
        resumed = ReplayLedger.from_state(ledger.state(), sha)
        restored = Boundaries(**asdict(boundaries))
        self.assertEqual(resumed.unique_chat_labels, 5_000_250)
        self.assertEqual(restored.decisions(21, resumed.unique_chat_labels), ())
        self.assertEqual(restored.decisions(19_465, resumed.unique_chat_labels),
                         ("branch_checkpoint", "hold"))
        self.assertFalse(restored.qat_enabled(19_464))
        self.assertTrue(restored.qat_enabled(19_465))


if __name__ == "__main__":
    unittest.main()
