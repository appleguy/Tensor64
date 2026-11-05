import unittest
from dataclasses import asdict

from experiments.g2b_sft_design.boundaries import Boundaries


class BoundariesTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
