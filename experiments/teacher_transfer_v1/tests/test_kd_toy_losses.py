"""SYNTHETIC/TOY KD loss regression tests (no teacher, no GPU, no repository data)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import kd_toy_losses as kt

HERE = Path(__file__).resolve().parents[1]


def test_toy_reproduces_stored_result():
    out = subprocess.run([sys.executable, str(HERE / "kd_toy_losses.py")], check=True, capture_output=True, text=True).stdout
    assert json.loads(out) == json.loads((HERE / "kd_toy_losses_RESULT.json").read_text())


def test_finite_difference_gradients_pass():
    p = kt.teacher_distribution()
    top = np.argsort(p)[-8:]
    z = np.log(p) + np.linspace(-1, 1, len(p))
    for name in ("full_fkl", "bucket_fkl", "renorm_topk", "full_rkl"):
        assert kt.finite_difference(name, z, p, top)


def test_bucket_gradient_equals_full_when_tail_shape_matches():
    # Bucket KL keeps top-k exactly and the tail aggregate only: with the student's tail split
    # proportional to the teacher's, its gradient is the full forward-KL gradient to rounding.
    p = kt.teacher_distribution()
    top = np.argsort(p)[-8:]
    tail = np.setdiff1d(np.arange(len(p)), top)
    q = p.copy()
    q[top] *= 1.3
    q[tail] *= (1 - q[top].sum()) / q[tail].sum()
    q /= q.sum()
    assert not np.isclose(q[tail].sum(), p[tail].sum())
    z = np.log(q)
    gb = kt.loss_grad("bucket_fkl", z, p, top)[1]
    gf = kt.loss_grad("full_fkl", z, p, top)[1]
    np.testing.assert_allclose(gb, gf, atol=1e-12)


def test_conditional_topk_leaves_tail_gradient_zero():
    p = kt.teacher_distribution()
    top = np.argsort(p)[-8:]
    tail = np.setdiff1d(np.arange(len(p)), top)
    g = kt.loss_grad("renorm_topk", np.log(p) + 0.3, p, top)[1]
    assert np.all(g[tail] == 0.0)
