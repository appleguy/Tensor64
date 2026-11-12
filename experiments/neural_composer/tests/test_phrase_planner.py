"""Seeded hierarchical phrase planner tests (no torch, GPU, or console)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.neural_composer import phrase_planner as pp
from experiments.neural_composer import score

REPO_ROOT = Path(__file__).resolve().parents[3]


class PhrasePlannerTests(unittest.TestCase):
    def test_seeded_determinism_across_cli_runs(self):
        a = pp.build_score(seed=7, bars=16)
        b = pp.build_score(seed=7, bars=16)
        self.assertEqual(a, b)
        digests = set()
        with tempfile.TemporaryDirectory() as temp:
            for run in range(2):
                out = Path(temp) / f"seed7-{run}.t64s"
                subprocess.run(
                    [sys.executable, "-m",
                     "experiments.neural_composer.phrase_planner",
                     "--seed", "7", "--bars", "16", "--out", str(out)],
                    cwd=REPO_ROOT, check=True, capture_output=True)
                digests.add(hashlib.sha256(out.read_bytes()).digest())
                self.assertEqual(score.load(out), a)
        self.assertEqual(len(digests), 1)
        variants = {tuple(pp.build_score(seed=s, bars=16)) for s in range(4)}
        self.assertGreater(len(variants), 1)

    def test_export_deterministic_for_fixed_seed(self):
        from experiments.neural_composer.n64 import make_demo
        with tempfile.TemporaryDirectory() as temp:
            headers = set()
            scores = set()
            for run in range(2):
                out_score = Path(temp) / f"planner-{run}.t64s"
                out_header = Path(temp) / f"demo_score-{run}.h"
                make_demo.write_score(out_score, "planner", seed=7, bars=16)
                make_demo.write_header(out_score, out_header)
                scores.add(hashlib.sha256(out_score.read_bytes()).hexdigest())
                headers.add(hashlib.sha256(out_header.read_bytes()).hexdigest())
                self.assertIn(b"t64s_demo", out_header.read_bytes())
            self.assertEqual(len(scores), 1)
            self.assertEqual(len(headers), 1)

    def test_section_repetition_visible(self):
        rows = pp.build_score(seed=11, bars=16)
        self.assertEqual(len(rows), 16 * pp.STEPS_PER_BAR)
        plan = pp.section_plan(16)
        self.assertGreaterEqual(plan.count("A"), 2)
        # Phrase 6 (bars 12-13) reprises phrase 0 (bars 0-1) exactly.
        self.assertEqual(plan[6], "A")
        self.assertEqual(rows[:2 * pp.STEPS_PER_BAR],
                         rows[12 * pp.STEPS_PER_BAR:14 * pp.STEPS_PER_BAR])
        # A' keeps the shape but changes notes from the opening A.
        self.assertNotEqual(rows[:2 * pp.STEPS_PER_BAR],
                            rows[2 * pp.STEPS_PER_BAR:4 * pp.STEPS_PER_BAR])

    def test_bass_notes_are_chord_tones(self):
        rows = pp.build_score(seed=2, bars=16)
        for bar in range(16):
            allowed = {pp._pitch(d) % 12 for d in pp.chord_for_bar(bar)}
            start = bar * pp.STEPS_PER_BAR
            for row in rows[start:start + pp.STEPS_PER_BAR]:
                if row[2]:
                    self.assertIn(row[2] % 12, allowed)

    def test_every_pitch_in_midi_range(self):
        rows = pp.build_score(seed=5, bars=16)
        for row in rows:
            for value in row:
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, 127)
        for voice in range(3):
            self.assertTrue(any(row[voice] for row in rows))

    def test_percussion_lane_never_pitched(self):
        rows = pp.build_score(seed=8, bars=16)
        percussion = {row[3] for row in rows if row[3]}
        self.assertTrue(percussion)
        self.assertTrue(percussion <= set(pp.PERCUSSION_CODES))
        pitched = {value for row in rows for value in row[:3] if value}
        self.assertFalse(percussion & pitched)


if __name__ == "__main__":
    unittest.main()
