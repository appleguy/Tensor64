"""Offline tests for scripts/t64_research_check.py (b-913l.7).

Covers the three things the steering contract depends on: a steered lane with a
current LEDGER.tsv is digested, a lane that stops learning is flagged, and the
flag digest goes out over the native Gas City transport (never the retired
peer-mail binary). No mail is sent: the script is driven with --no-mail and a
fake gc on PATH for the transport check.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/t64_research_check.py"
HEADER = "pass\tutc\tkind\tnew_facts\tdecision_delta\tfact\tsource\tnext\n"


def lane(root, name, rows, result="Incomplete: pass 3, gap remains", budget="12"):
    d = root / name
    d.mkdir(parents=True)
    (d / "STEERED").write_text("")
    (d / "PASS_BUDGET").write_text(budget + "\n")
    (d / "RESULT.md").write_text(result + "\n")
    (d / "LEDGER.tsv").write_text(HEADER + "".join(rows))
    return d


def run(lanes, state, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--lanes", str(lanes), "--state", str(state), *extra],
        capture_output=True, text=True, timeout=60)


def test_digest_row_per_steered_lane_and_dry_run_writes_nothing(tmp_path):
    lanes = tmp_path / "lanes"
    state = tmp_path / "state"
    lane(lanes, "t64-retro-mix", ["1\t2026-11-25T00:00Z\tground-truth\t1\tshift\t0.8% retro vs 3500 bp\trepo:a\tnext\n"])
    lane(lanes, "t64-unsteered", ["1\t2026-11-25T00:00Z\texperiment\t1\tflip\tx\trepo:b\tnext\n"])
    (lanes / "t64-unsteered" / "STEERED").unlink()

    p = run(lanes, state, "--dry-run")
    assert p.returncode == 0, p.stderr
    lines = [line for line in p.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, p.stdout
    assert lines[0].split("\t")[1] == "t64-retro-mix"
    assert not (state / "digest.tsv").exists()


def test_dry_lane_is_flagged_and_digested(tmp_path):
    lanes = tmp_path / "lanes"
    state = tmp_path / "state"
    rows = [f"{i}\t2026-11-25T00:00Z\tsearch\t0\tnone\t-\trepo:a\tnext\n" for i in range(1, 4)]
    lane(lanes, "t64-score", rows)

    p = run(lanes, state, "--no-mail")
    assert p.returncode == 0, p.stderr
    digest = (state / "digest.tsv").read_text().strip().splitlines()
    assert len(digest) == 1, digest
    cols = digest[0].split("\t")
    assert cols[1] == "t64-score"
    assert cols[6] == "3"            # three dry rows
    assert "dry" in cols[7]
    # --no-mail must not start the 12 h dedupe window: the next real run still alerts.
    seen = json.load(open(state / "mailed.json"))
    assert "t64-score:dry" not in seen


def test_flags_sent_through_gc_not_peer_mail(tmp_path):
    """A flagged lane must reach tensor64-lead via `gc mail send`."""
    lanes = tmp_path / "lanes"
    state = tmp_path / "state"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "gc-argv.json"
    fake_gc = bin_dir / "gc"
    fake_gc.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > {argv_log}\n"
        "exit 0\n")
    fake_gc.chmod(0o755)
    rows = [f"{i}\t2026-11-25T00:00Z\tsearch\t0\tnone\t-\trepo:a\tnext\n" for i in range(1, 4)]
    lane(lanes, "t64-retro-mix", rows)

    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    p = subprocess.run(
        [sys.executable, str(SCRIPT), "--lanes", str(lanes), "--state", str(state)],
        capture_output=True, text=True, timeout=60, env=env)
    assert p.returncode == 0, p.stderr
    assert argv_log.exists(), p.stdout + p.stderr
    argv = argv_log.read_text().splitlines()
    assert argv[:3] == ["mail", "send", "--city"], argv
    assert "tensor64-lead" in argv
    seen = json.load(open(state / "mailed.json"))
    assert "t64-retro-mix:dry" in seen


def test_rescaffolded_lane_resets_counters(tmp_path):
    """A new STEERED marker starts a new question: stale base history must not flag it."""
    lanes = tmp_path / "lanes"
    state = tmp_path / "state"
    state.mkdir()
    rows = ["1\t2026-11-25T00:00Z\tground-truth\t1\tshift\told fact\trepo:a\tnext\n"]
    d = lane(lanes, "t64-retro-mix", rows, result="Done: previous answer")
    stale = {"_base": {"t64-retro-mix": {"k0": 1, "hash": "deadbeef", "changes": 7}}}
    (state / "mailed.json").write_text(json.dumps(stale))

    p = run(lanes, state, "--dry-run")
    assert p.returncode == 0, p.stderr
    cols = [line for line in p.stdout.splitlines() if line.strip()][0].split("\t")
    assert cols[3] == "0", cols           # passes reset with the new question
    assert cols[7] == "ok", cols
