"""CPU-only receipt gate tests. No CUDA availability probe or allocations."""
import unittest
from experiments.t64_quality.opt_ab.run_ab import compare_losses


class TestParityGate(unittest.TestCase):
    def row(self, step=1, nll=3.0, loss=3.1, finite=True):
        return dict(step=step, nll=nll, loss=loss, finite_grad=finite)

    def test_pass_and_fail_every_step_including_unlogged(self):
        reference = [self.row(1), self.row(2), self.row(3)]
        self.assertTrue(compare_losses(reference, reference, 1e-4, 1e-4)[0])
        changed = [self.row(1), self.row(2, nll=3.01), self.row(3)]
        passed, rows = compare_losses(reference, changed, 1e-4, 1e-4)
        self.assertFalse(passed)
        self.assertFalse(rows[1]["pass"])

    def test_nonfinite_missing_steps_aux_drift_and_gradients_fail(self):
        for altered in ([self.row(nll=float("nan"))], [], [self.row(step=2)],
                        [self.row(loss=3.11)], [self.row(finite=False)]):
            self.assertFalse(compare_losses([self.row()], altered, 1e-4, 1e-4)[0])


if __name__ == "__main__":
    unittest.main()
