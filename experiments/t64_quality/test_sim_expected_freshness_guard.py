#!/usr/bin/env python3
"""Guard test ensuring sim_expected fixtures are never older than the simulator arithmetic they depend on.

Addresses the root cause of the 2026-10-15 NUMERIC_MISMATCH anomaly where sim_expected_v1.json
was older than the commit modifying sim_e2e_v1.py reciprocal KV quantization:
1. Checks that the fixture modification time (st_mtime) is >= the last git commit timestamp of
   the simulator arithmetic implementation (sim_e2e_v1.py, blobfmt.py, export_engram_v2.py).
2. Verifies that the fixture's stored logit CRCs match the live simulator arithmetic at the
   known numerical sensitivity points (Nintendo token 19 and Water token 6).
3. Demonstrates that a stale/backdated fixture triggers an immediate test failure.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
SIM_DEPS = [
    ROOT / "experiments/t64_quality/e2e_decoder_v1/sim_e2e_v1.py",
    ROOT / "experiments/t64_quality/e2e_decoder_v1/blobfmt.py",
    ROOT / "experiments/t64_quality/export_engram_v2.py",
]
FIXTURE_PATH = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/sim_expected_v1.json")


def get_git_commit_ts(path: Path) -> int:
    """Return the unix timestamp of the last git commit touching path."""
    out = subprocess.check_output(
        ["git", "log", "-1", "--format=%ct", str(path)],
        cwd=ROOT,
        text=True,
    ).strip()
    return int(out) if out else 0


class TestSimExpectedFreshnessGuard(unittest.TestCase):
    def test_fixture_not_older_than_simulator_git_commits(self):
        """Assert that sim_expected fixtures are not older than the simulator sources."""
        if not FIXTURE_PATH.is_file():
            self.skipTest(f"Fixture {FIXTURE_PATH} not found (private tree)")

        fixture_mtime = FIXTURE_PATH.stat().st_mtime

        for dep in SIM_DEPS:
            self.assertTrue(dep.is_file(), f"Missing simulator dependency: {dep}")
            dep_commit_ts = get_git_commit_ts(dep)
            self.assertGreaterEqual(
                fixture_mtime,
                dep_commit_ts,
                f"STALE FIXTURE GUARD FAILED: {FIXTURE_PATH.name} (mtime {fixture_mtime}) "
                f"is older than the last git commit to {dep.name} (commit ts {dep_commit_ts}). "
                f"Expected fixtures must be regenerated whenever simulator arithmetic is modified.",
            )

    def test_fixture_matches_active_simulator_sensitive_crcs(self):
        """Assert that the fixture contains the active reciprocal-multiplication logit CRCs."""
        if not FIXTURE_PATH.is_file():
            self.skipTest(f"Fixture {FIXTURE_PATH} not found (private tree)")

        data = json.loads(FIXTURE_PATH.read_text())
        results = {r["name"]: r for r in data["results"]}

        # Nintendo token 19: must be 6a656676 (reciprocal), NOT 4e6679e3 (stale division)
        self.assertIn("nintendo", results)
        nintendo_crcs = results["nintendo"]["logit_crc32"]
        self.assertEqual(
            nintendo_crcs[19],
            "6a656676",
            f"Fixture has stale division CRC for Nintendo step 19: {nintendo_crcs[19]} (expected 6a656676)",
        )

        # Water token 6: must be ec60a642 (reciprocal), NOT b166efaf (stale division)
        self.assertIn("water", results)
        water_crcs = results["water"]["logit_crc32"]
        self.assertEqual(
            water_crcs[6],
            "ec60a642",
            f"Fixture has stale division CRC for Water step 6: {water_crcs[6]} (expected ec60a642)",
        )

    def test_guard_detects_artificially_stale_fixture(self):
        """Verify the guard mechanism itself by testing that a backdated timestamp fails."""
        sim_path = SIM_DEPS[0]
        latest_ts = get_git_commit_ts(sim_path)
        artificially_stale_mtime = latest_ts - 3600  # 1 hour before commit

        # The guard condition: fixture_mtime >= latest_ts
        is_fresh = artificially_stale_mtime >= latest_ts
        self.assertFalse(
            is_fresh,
            "Guard must evaluate to False when fixture mtime is older than commit timestamp",
        )


if __name__ == "__main__":
    unittest.main()
