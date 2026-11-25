"""Offline tests for scripts/t64_lane_init.py (b-913l.7).

The checker only steers lanes that carry STEERED plus a valid LEDGER.tsv header, so the
scaffold must produce exactly those files, keep an existing ledger's rows, and mark a lane
STEERED only once the rest of the lane is on disk.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INIT = REPO / "scripts" / "t64_lane_init.py"
HEADER = "pass\tutc\tkind\tnew_facts\tdecision_delta\tfact\tsource\tnext"


def init(lanes, *extra):
    return subprocess.run(
        [sys.executable, str(INIT), "--lanes", str(lanes), "--name", "t64-retro-mix",
         "--title", "Corrected retro mix", "--bead", "b-913l.8",
         "--option", "keep 0.8%", "--option", "add 35% retro", *extra],
        capture_output=True, text=True, timeout=60)


def test_scaffold_writes_question_card_budget_ledger_and_marker(tmp_path):
    lanes = tmp_path / "lanes"
    p = init(lanes)
    assert p.returncode == 0, p.stderr
    d = lanes / "t64-retro-mix"
    card = (d / "TASK.md").read_text()
    assert "## Question card" in card
    assert "b-913l.8" in card
    assert "add 35% retro" in card
    assert (d / "PASS_BUDGET").read_text().strip() == "12"
    assert (d / "LEDGER.tsv").read_text().strip() == HEADER
    assert (d / "STEERED").exists()


def test_rerun_refuses_and_preserves_ledger_rows(tmp_path):
    lanes = tmp_path / "lanes"
    assert init(lanes).returncode == 0
    ledger = lanes / "t64-retro-mix" / "LEDGER.tsv"
    with open(ledger, "a") as f:
        f.write("1\t2026-11-25T00:00Z\tground-truth\t1\tshift\t0.8% retro\trepo:a\tnext\n")

    p = init(lanes)
    assert p.returncode != 0
    assert "already exists" in (p.stderr + p.stdout)
    assert "ground-truth" in ledger.read_text()

    assert init(lanes, "--force").returncode == 0
    assert "ground-truth" in ledger.read_text()   # rows are evidence, never rewritten
