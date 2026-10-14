import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments.t64_quality.eval_english_facts_sampled_v1 import select_next


class Sampled(unittest.TestCase):
    def test_top_p_keeps_nucleus_only(self):
        logits = torch.log(torch.tensor([[0.6, 0.3, 0.05, 0.03, 0.02]]))
        g = torch.Generator().manual_seed(0)
        picks = {int(select_next(logits, torch.tensor([], dtype=torch.long), 1.0, 0.9, 1.0, g)) for _ in range(300)}
        self.assertEqual(picks, {0, 1})  # 0.6+0.3 reaches 0.9 -> only the two top tokens

    def test_repetition_penalty_and_determinism(self):
        logits = torch.tensor([[2.0, 1.9, -1.0]])
        hist = torch.tensor([0])
        n = 0
        for s in range(3000):
            g = torch.Generator().manual_seed(s)
            n += int(select_next(logits, hist, 1.0, 1.0, 1.1, g)) == 0
        base = sum(int(select_next(logits, torch.tensor([], dtype=torch.long), 1.0, 1.0, 1.0,
                                   torch.Generator().manual_seed(s))) == 0 for s in range(3000))
        self.assertLess(n, base)
        a = select_next(logits, hist, 0.7, 0.9, 1.1, torch.Generator().manual_seed(5))
        b = select_next(logits, hist, 0.7, 0.9, 1.1, torch.Generator().manual_seed(5))
        self.assertEqual(int(a), int(b))
        neg = select_next(torch.tensor([[-5.0, -5.1]]), torch.tensor([0]), 1.0, 0.01, 1.1, torch.Generator().manual_seed(0))
        self.assertEqual(int(neg), 1)  # negative logit of a seen token is pushed down (x1.1)


if __name__ == "__main__":
    unittest.main()
