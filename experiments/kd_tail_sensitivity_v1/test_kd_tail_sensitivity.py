"""T-73 acceptance tests (CPU only, deterministic, no cache mutation, no lockbox).

Run from the repo root (single acceptance command):
    /opt/homebrew/bin/python3.11 -m unittest experiments.kd_tail_sensitivity_v1.test_kd_tail_sensitivity -v
or directly:
    /opt/homebrew/bin/python3.11 experiments/kd_tail_sensitivity_v1/test_kd_tail_sensitivity.py

Verifies:
  * the independent float64 reference matches the pinned torch kd_term (loss + autograd grad);
  * conservation: softmax closure, teacher q+tail=1, gradient shift-invariance, non-negative
    loss, and (when the pinned cache is present) all-row sum(vals)+tail closure per chunk;
  * limiting cases: t=0 reduces to CE against the embedded 32-point teacher; concentrated
    missing token shows the bucket gradient blind to where the tail mass sits;
  * same-top32/different-tail negative control: identical bucket loss + cached gradients for
    different within-tail student allocations, while true CE against a fixed synthetic
    full-vocabulary teacher must differ (and vice versa on the teacher side).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
_root = _here.parent.parent
for _pth in (str(_here), str(_root)):
    if _pth not in sys.path:
        sys.path.insert(0, _pth)

import kd_tail_ref as ref  # noqa: E402
import sensitivity_experiments as sx  # noqa: E402
import torch  # noqa: E402
from experiments.t64_quality.kd_loss_v1 import kd_term  # noqa: E402

V, C, M = sx.V, sx.C, sx.M
T_BASE = 0.05


def torch_case(lg64, q, t):
    lg = torch.tensor(lg64, dtype=torch.float32).reshape(1, 1, V).requires_grad_(True)
    y = torch.zeros(1, 1, dtype=torch.int64)
    ti = torch.tensor(C, dtype=torch.int64).reshape(1, 1, 32)
    qt = torch.tensor(q, dtype=torch.float32).reshape(1, 1, 32)
    tt = torch.tensor([t], dtype=torch.float32).reshape(1, 1)
    v = torch.ones(1, 1, dtype=torch.bool)
    loss = kd_term(lg, y, ti, qt, tt, v)
    loss.backward()
    return float(loss.item()), lg.grad.reshape(-1).detach().numpy()


class TestReferenceMatchesTorch(unittest.TestCase):
    def test_reference_matches_torch(self):
        q = sx.teacher_q(T_BASE)
        for alloc in ("A_uniform", "B_concentrated", "E_missing_token"):
            for t in (0.0, T_BASE, 0.5):
                qq = sx.teacher_q(t)
                lg = np.log(sx.student_p(alloc))
                loss_ref = float(ref.bucket_loss64(lg, qq, t, C))
                grad_ref = ref.bucket_grad64(lg, qq, t, C)
                loss_t, grad_t = torch_case(lg, qq, t)
                self.assertLess(abs(loss_ref - loss_t), 1e-5, (alloc, t, loss_ref, loss_t))
                self.assertLess(float(np.abs(grad_ref - grad_t).max()), 1e-4, (alloc, t))

    def test_finite_difference_matches_analytic(self):
        q = sx.teacher_q(T_BASE)
        lg = np.log(sx.student_p("B_concentrated"))
        g = ref.bucket_grad64(lg, q, T_BASE, C)
        fd = ref.finite_diff_grad64(lg, q, T_BASE, C)
        self.assertLess(float(np.abs(g - fd).max()), 1e-9)


class TestConservation(unittest.TestCase):
    def test_synthetic_conservation(self):
        q = sx.teacher_q(T_BASE)
        self.assertLess(abs(float(q.sum()) + T_BASE - 1.0), 1e-14)
        for alloc in ("A_uniform", "B_concentrated", "C_split", "D_mostly_one", "E_missing_token"):
            p = sx.student_p(alloc)
            self.assertLess(abs(float(p.sum()) - 1.0), 1e-14, alloc)
            lg = np.log(p)
            self.assertLess(abs(float(ref.softmax64(lg).sum()) - 1.0), 1e-12)
            g = ref.bucket_grad64(lg, q, T_BASE, C)
            self.assertLess(abs(float(g.sum())), 1e-11, f"shift invariance {alloc}")
            self.assertGreaterEqual(float(ref.bucket_loss64(lg, q, T_BASE, C)), 0.0)

    def test_pinned_cache_closure(self):
        root = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/"
                    "lfm25_distillation_sco139_v1/attempt02")
        if not root.exists():
            self.skipTest("pinned cache root not present on this host")
        manifest = json_loads(root / "QUALIFIED_PARTIAL_000_003.json")
        def resolve(rel: str) -> Path:
            # manifest paths are relative to the Windows production dir (cache8_v2/);
            # the import flattened chunks into the cache root. Hash pins still gate use.
            rel = rel.replace("\\", "/")
            cands = [root / rel]
            if rel.startswith("cache8_v2/"):
                cands.append(root / rel[len("cache8_v2/"):])
            for c in cands:
                if c.is_file():
                    return c
            self.skipTest(f"pinned cache file not present: {rel}")
        for entry in manifest["shards"]:
            with np.load(resolve(entry["payload"]["path"]), mmap_mode="r", allow_pickle=False) as z:
                vals = np.asarray(z["vals"], dtype=np.float64)
                tail = np.asarray(z["tail"], dtype=np.float64)
            err = float(np.abs(vals.sum(axis=1) + tail - 1.0).max())
            self.assertLessEqual(err, 2e-6, entry["payload"]["path"])


def json_loads(p):
    import json
    return json.loads(p.read_text())


class TestLimitingCases(unittest.TestCase):
    def test_tail_zero_equals_embedded_ce(self):
        q0 = sx.teacher_q(0.0)
        p = sx.student_p("A_uniform")
        lg = np.log(p)
        p_embed = np.zeros(V)
        p_embed[C] = q0
        self.assertLess(abs(float(ref.bucket_loss64(lg, q0, 0.0, C)) - ref.ce_full64(p, p_embed)), 1e-12)
        g = ref.bucket_grad64(lg, q0, 0.0, C)
        self.assertLess(float(np.abs(g - (p - p_embed)).max()), 1e-12)

    def test_large_tail_consistent(self):
        q = sx.teacher_q(0.5)
        p = sx.student_p("A_uniform")
        lg = np.log(p)
        loss_ref = float(ref.bucket_loss64(lg, q, 0.5, C))
        loss_t, grad_t = torch_case(lg, q, 0.5)
        self.assertLess(abs(loss_ref - loss_t), 1e-5)
        self.assertLess(float(np.abs(ref.bucket_grad64(lg, q, 0.5, C) - grad_t).max()), 1e-4)

    def test_concentrated_missing_token_blind_spot(self):
        """Teacher tail concentrated on M while student E puts ~0 mass there: the bucket
        gradient at M is ~0 (it only sees the tail bucket), true CE gradient is large."""
        q = sx.teacher_q(T_BASE)
        pE = sx.student_p("E_missing_token")
        tv = ref.make_teacher_completion(q, T_BASE, C, V, "concentrated")
        self.assertGreater(float(tv[M]), 0.04)
        self.assertLess(float(pE[M]), 1e-3)
        self.assertLess(float(np.abs(ref.bucket_grad64(np.log(pE), q, T_BASE, C)[M])), 1e-4)
        self.assertLess(float((pE - tv)[M]), -0.04)


class TestSameTop32DifferentTailControl(unittest.TestCase):
    def setUp(self):
        self.q = sx.teacher_q(T_BASE)
        self.alocs = ("A_uniform", "B_concentrated", "C_split", "D_mostly_one")
        self.ps = {a: sx.student_p(a) for a in self.alocs}
        self.comps = {k: ref.make_teacher_completion(self.q, T_BASE, C, V, k)
                      for k in ("uniform", "concentrated", "split")}

    def test_bucket_objective_identical(self):
        losses, gcs, aggs = [], [], []
        for a in self.alocs:
            lg = np.log(self.ps[a])
            losses.append(float(ref.bucket_loss64(lg, self.q, T_BASE, C)))
            gcs.append(ref.bucket_grad64(lg, self.q, T_BASE, C)[C])
            aggs.append(float(ref.bucket_grad64(lg, self.q, T_BASE, C)[sx.NON].sum()))
        self.assertLess(max(losses) - min(losses), 1e-14)
        for i in (1, 2, 3):
            self.assertLess(float(np.abs(gcs[0] - gcs[i]).max()), 1e-14)
        self.assertLess(max(aggs) - min(aggs), 1e-12)

    def test_true_ce_must_differ(self):
        ce = {a: ref.ce_full64(self.ps[a], self.comps["concentrated"]) for a in self.alocs}
        self.assertGreater(max(ce.values()) - min(ce.values()), 0.01)

    def test_teacher_side_invisibility(self):
        # A non-uniform student is needed: a uniform within-tail student is mathematically
        # indifferent to the teacher's tail allocation (constant log p over the tail), so
        # its true CE would not differ either.
        p = self.ps["B_concentrated"]
        lg = np.log(p)
        bl = [float(ref.bucket_loss64(lg, self.q, T_BASE, C)) for _ in self.comps]
        self.assertLess(max(bl) - min(bl), 1e-14)
        ce = {k: ref.ce_full64(p, tv) for k, tv in self.comps.items()}
        self.assertGreater(max(ce.values()) - min(ce.values()), 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
