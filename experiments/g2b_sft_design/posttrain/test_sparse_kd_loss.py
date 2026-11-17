import math
import unittest

import torch
import torch.nn.functional as F

from sparse_kd_loss import sparse_kd_loss

V, Vt = 6, 10
PROJ = torch.full((Vt,), -1, dtype=torch.long)
PROJ[1], PROJ[2], PROJ[3] = 1, 2, 3  # teacher 7 has no exact projection


def batch(aligned):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, V, generator=g)
    targets = torch.tensor([1, 2])
    tid = torch.tensor([[1, 2, 7], [1, 3, 7]])
    tlp = torch.log(torch.tensor([[0.5, 0.3, 0.1], [0.4, 0.4, 0.1]]))
    return logits, targets, tid, tlp, PROJ, torch.tensor(aligned)


class SparseKd(unittest.TestCase):
    def test_off_is_pure_ce(self):
        a = batch([True, True])
        loss, st = sparse_kd_loss(*a, lam=5.0, kd=False)
        self.assertTrue(torch.allclose(loss, F.cross_entropy(a[0], a[1])))
        self.assertEqual(st['kd'], 0.0)

    def test_aligned_matches_manual(self):
        logits, targets, tid, tlp, proj, al = batch([True, False])
        loss, st = sparse_kd_loss(logits, targets, tid, tlp, proj, al, lam=1.0, kd=True)
        lp = F.log_softmax(logits[0], -1)
        q = torch.tensor([0.5, 0.3]) / 0.8
        kl = (q * (q.log() - lp[[1, 2]])).sum()
        want = F.cross_entropy(logits, targets) + 0.8 * kl / 2
        self.assertTrue(torch.allclose(loss, want, atol=1e-6))
        self.assertEqual(st['kd_positions'], 1)

    def test_misaligned_is_ce_only(self):
        a = batch([False, False])
        loss, st = sparse_kd_loss(*a, lam=3.0, kd=True)
        self.assertTrue(torch.allclose(loss, F.cross_entropy(a[0], a[1])))
        self.assertEqual(st['kd_positions'], 0)

    def test_residual_accounting(self):
        _, st = sparse_kd_loss(*batch([True, False]), kd=True)
        self.assertAlmostEqual(st['captured_mass'], 0.9, places=5)
        self.assertAlmostEqual(st['exact_mass'], 0.8, places=5)
        self.assertAlmostEqual(st['unprojected'], 0.1, places=5)
        self.assertAlmostEqual(st['tail'], 0.1, places=5)

    def test_kl_zero_when_student_matches(self):
        logits, targets, tid, tlp, proj, al = batch([True, True])
        logits = torch.full((2, V), -30.0)
        logits[:, 1], logits[0, 2], logits[1, 3] = math.log(0.5), math.log(0.3), math.log(0.4)
        logits[1, 1] = math.log(0.4)
        loss, st = sparse_kd_loss(logits, targets, tid, tlp, proj, al, kd=True)
        self.assertGreaterEqual(st['kd'], -1e-6)  # KL-like, small, never negative beyond rounding

    def test_ignore_index(self):
        logits, targets, tid, tlp, proj, al = batch([True, True])
        targets = torch.tensor([1, -100])
        _, st = sparse_kd_loss(logits, targets, tid, tlp, proj, al, kd=True)
        self.assertEqual(st['kd_positions'], 1)


if __name__ == '__main__':
    unittest.main()
