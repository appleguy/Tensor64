import math
import unittest

from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.global_target_ce import global_target_loss


class GlobalTargetCETest(unittest.TestCase):
    def test_unequal_masked_microbatches_match_global_gradient(self):
        # Binary CE with shared scalar model parameter; None denotes a masked target.
        batches = [[(1.0, 1), (2.0, 0), None], [(3.0, 1), None, None]]
        def loss_and_gradient(w, rows):
            values = [(x, y) for item in rows if item is not None for x, y in [item]]
            losses = [math.log1p(math.exp(w * x)) - y * w * x for x, y in values]
            gradients = [(1 / (1 + math.exp(-w * x)) - y) * x for x, y in values]
            return sum(losses) / len(values), sum(gradients) / len(values)
        per_batch = [loss_and_gradient(.4, rows) for rows in batches]
        total = sum(item is not None for rows in batches for item in rows)
        weighted = sum(global_target_loss(g, 0, sum(x is not None for x in rows), total, 2, 0)
                       for rows, (_, g) in zip(batches, per_batch))
        oracle = loss_and_gradient(.4, [item for rows in batches for item in rows])[1]
        old = sum(g for _, g in per_batch) / 2
        self.assertAlmostEqual(weighted, oracle, places=12)
        self.assertGreater(abs(weighted - old), .01)
        self.assertAlmostEqual(sum(global_target_loss(0, 3, 1, 3, 2, .2) for _ in batches), .6)


if __name__ == '__main__':
    unittest.main()
