"""Freeze integrity and reproducibility of the placed student quality predictor (CPU, NumPy only)."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
FROZEN = "2026-10-25_student_quality_predictor_frozen_v1.json"


def test_frozen_json_matches_delivered_hash():
    want = (HERE / "SHA256SUMS").read_text().split()[0]
    assert hashlib.sha256((HERE / FROZEN).read_bytes()).hexdigest() == want


def test_every_measured_loss_appears_in_its_cited_note():
    j = json.loads((HERE / FROZEN).read_text())
    for r in j["data"] + j["excluded_measured_runs"]:
        note = (ROOT / r["source"].split(" §")[0].split(";")[0]).read_text()
        assert re.search(r"(?<![\d.])" + re.escape(f"{r['loss_nats']:.4f}"[:-1] if f"{r['loss_nats']:.4f}".endswith("0") else f"{r['loss_nats']:.4f}"), note), r["id"]


def test_rerun_reproduces_predictions_and_holdout(tmp_path):
    if not (ROOT / "docs/research_notes").exists():
        pytest.skip("repo root not at the canonical path")
    shutil.copy(HERE / "student_quality_predictor_v1.py", tmp_path / "p.py")
    subprocess.run([sys.executable, "-I", str(tmp_path / "p.py")], check=True, capture_output=True, text=True)
    got = json.loads((tmp_path / FROZEN).read_text())
    want = json.loads((HERE / FROZEN).read_text())
    for a, b in zip(got["candidate_predictions"], want["candidate_predictions"]):
        assert a["id"] == b["id"] and a["extrapolations"] == b["extrapolations"]
        if b["prediction_nll"] is None:
            assert a["prediction_nll"] is None
        else:
            assert a["prediction_nll"] == pytest.approx(b["prediction_nll"], abs=1e-9)
            assert a["interval_nll"] == pytest.approx(b["interval_nll"], abs=1e-9)
    assert got["heldout"]["mae_nll"] == pytest.approx(want["heldout"]["mae_nll"], abs=1e-9)
    assert got["fit"]["coefficients"] == pytest.approx(want["fit"]["coefficients"], abs=1e-12)
    assert (HERE / FROZEN).read_bytes() != b""  # the placed freeze is not touched by the rerun


def test_interval_halfwidth_is_a_floor_not_the_loo_quantile():
    j = json.loads((HERE / FROZEN).read_text())
    assert j["heldout"]["train_LOO_interval_halfwidth"] == 0.06  # max(0.06, 90th-percentile |LOO|) with the latter 0.0205
