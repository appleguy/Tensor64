"""Init-arm helpers: the placed SYNTHETIC/TOY probe and the real-table energy-share tool (no teacher, no GPU)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import init_arms_toy_probe as probe
import init_table_spectrum as spec

HERE = Path(__file__).resolve().parents[1]


def _runs():
    return json.loads((HERE / "init_arms_toy_probe_RESULT.json").read_text())


@pytest.mark.parametrize("idx,seed", [(0, 1996), (1, 1997)])
def test_toy_probe_reproduces_stored_result(idx, seed):
    out = subprocess.run([sys.executable, str(HERE / "init_arms_toy_probe.py"), "--seed", str(seed)],
                         check=True, capture_output=True, text=True).stdout
    got, want = json.loads(out), _runs()[idx]
    assert got["seed"] == want["seed"] == seed and got["label"] == "SYNTHETIC/TOY"
    for arm in want["arms"]:
        for key in ("initial_ce_nats", "top1"):
            assert got["arms"][arm][key] == pytest.approx(want["arms"][arm][key], abs=1e-9)
    assert got["delta_projected_minus_random_ce_nats"] < 0


def test_toy_probe_rejects_bad_geometry():
    r = subprocess.run([sys.executable, str(HERE / "init_arms_toy_probe.py"), "--rank", "40"],
                       capture_output=True, text=True)
    assert r.returncode != 0


def test_lowrank_factors_exact_and_balanced():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((50, 3)) @ rng.standard_normal((3, 12))
    b, a = probe.lowrank_factors(m, 3)
    assert np.allclose(b @ a, m, atol=1e-10)
    assert np.allclose(np.linalg.norm(b, axis=0), np.linalg.norm(a, axis=1))  # sqrt(s) split


def test_energy_shares_rank_and_monotone():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((200, 5)) @ rng.standard_normal((5, 40))
    e = spec.energy_shares(m, (1, 3, 5, 99))
    assert e[5] == pytest.approx(1.0) and e[99] == pytest.approx(1.0)
    assert e[1] < e[3] < e[5]


def test_pca_project_shape_and_variance():
    rng = np.random.default_rng(2)
    rows = rng.standard_normal((300, 4)) @ rng.standard_normal((4, 32)) + 0.5
    proj, kept = spec.pca_project(rows, 8)
    assert proj.shape == (300, 8)
    assert kept[8] == pytest.approx(1.0, abs=1e-5)  # rank-4 data: 8 axes hold all centred variance


def test_exact_rows_student_order_and_missing_string():
    teacher = {"model": {"vocab": {"a": 10, "b": 11, "c": 12}}, "added_tokens": [{"content": "<e>", "id": 99}]}
    student = {"model": {"vocab": {"<e>": 0, "<pad>": 1, "c": 2, "a": 3}}}
    assert spec.exact_rows(student, teacher) == [99, 12, 10]  # pad absent, student order kept
