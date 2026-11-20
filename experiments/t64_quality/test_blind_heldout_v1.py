#!/usr/bin/env python3
"""No-model smoke tests for the locked D640 prompt panel and blind sign-test machinery."""
from __future__ import annotations

import collections
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.t64_quality import blind_pairs
from experiments.t64_quality.sample_checkpoint_panel import PROSE, STORIES, load_heldout


ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "heldout_ontopic_v1.jsonl"


class BlindHeldoutTests(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(line) for line in PROMPTS.read_text().splitlines() if line.strip()]

    def test_fixture_balance_seal_and_exposure(self):
        self.assertEqual(len(self.rows), 72)
        self.assertEqual(collections.Counter(r["kind"] for r in self.rows),
                         {"story": 18, "explainer": 18, "howto": 18, "description": 18})
        self.assertEqual(len({r["id"] for r in self.rows}), 72)
        self.assertEqual(len({r["prompt"].casefold() for r in self.rows}), 72)
        exposed = {p.casefold() for p in STORIES + PROSE}
        self.assertFalse(exposed & {r["prompt"].casefold() for r in self.rows})
        self.assertTrue(all(r["source_split"] == "locked_test" and
                            r["training_admission"] is False and
                            r["prompt"].isascii() for r in self.rows))
        self.assertEqual(len(load_heldout(PROMPTS)), 72)

    def test_loader_rejects_training_admission(self):
        with tempfile.TemporaryDirectory() as scratch:
            bad = Path(scratch) / "bad.jsonl"
            row = dict(self.rows[0], training_admission=True)
            bad.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                load_heldout(bad)

    def test_blind_complete_and_sign_direction(self):
        self.assertAlmostEqual(blind_pairs.sign_p_superior(42, 27), 0.045593, places=5)
        self.assertGreater(blind_pairs.sign_p_superior(41, 28), 0.05)
        with tempfile.TemporaryDirectory() as scratch:
            d = Path(scratch)
            for name in ("candidate", "run1"):
                (d / f"{name}.jsonl").write_text("".join(
                    json.dumps({"kind": r["kind"], "prompt": r["prompt"],
                                "text": name, "new_tokens": 25, "stop": "eos"}) + "\n"
                    for r in self.rows
                ))
            arms = [f"candidate={d / 'candidate.jsonl'}", f"run1={d / 'run1.jsonl'}"]
            options = SimpleNamespace(arms=arms, out=d / "blind", seed=64011)
            with contextlib.redirect_stdout(io.StringIO()):
                blind_pairs.build(options)
            key = json.loads((d / "blind" / "key.json").read_text())
            self.assertEqual(len(key["items"]), 72)
            self.assertIn("25 tokens, eos", (d / "blind" / "sheet.md").read_text())
            with self.assertRaises(FileExistsError):
                blind_pairs.build(options)
            lines = []
            for i, (iid, item) in enumerate(key["items"].items()):
                winner = "candidate" if i < 42 else ("run1" if i < 69 else "=")
                vote = "=" if winner == "=" else ("A" if item["A"] == winner else "B")
                lines.append(f"{iid} {vote}")
            ratings = d / "blind" / "ratings.txt"
            ratings.write_text("\n".join(lines) + "\n")
            result = io.StringIO()
            with contextlib.redirect_stdout(result):
                blind_pairs.score(SimpleNamespace(dir=d / "blind", candidate="candidate",
                                                  require_complete=True))
            all_rows = json.loads(result.getvalue().splitlines()[0])
            self.assertEqual((all_rows["candidate"], all_rows["run1"], all_rows["tie"]),
                             (42, 27, 3))
            self.assertEqual(all_rows["preregistered_candidate"], "candidate")
            self.assertEqual(all_rows["sign_p_one_sided_candidate_better"],
                             round(blind_pairs.sign_p_superior(42, 27), 6))
            ratings.write_text("\n".join(lines[:-1]) + "\n")
            with self.assertRaises(ValueError):
                blind_pairs.score(SimpleNamespace(dir=d / "blind", candidate="candidate",
                                                  require_complete=True))
            other = json.loads((d / "run1.jsonl").read_text().splitlines()[0])
            other["prompt"] = "a mismatched prompt"
            (d / "run1.jsonl").write_text(json.dumps(other) + "\n")
            with self.assertRaises(ValueError):
                blind_pairs.build(SimpleNamespace(arms=arms, out=d / "different", seed=64011))


if __name__ == "__main__":
    unittest.main()
