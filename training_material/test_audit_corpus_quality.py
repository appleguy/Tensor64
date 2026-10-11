#!/usr/bin/env python3
"""Focused tests for the read-only retro corpus quality auditor."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import audit_corpus_quality as mod


def row(q: str, a: str, *, source: str, split: str = "train") -> dict[str, str]:
    return {
        "instruction": q, "output": a, "domain": "test",
        "source_id": source, "split": split,
        "rights_status": "approved", "known_by_date": "2000-01-01",
    }


class CorpusAuditTests(unittest.TestCase):
    def test_exact_and_whitespace_duplicates(self):
        stats = mod.audit([row("Hello!", "World.", source="a"), row("  hello! ", " world. ", source="a")])
        self.assertEqual(stats["exact_duplicate_rows"], 1)
        self.assertEqual(stats["unique_answers"], 1)
        self.assertAlmostEqual(stats["exact_duplicate_rate"], 0.5)

    def test_split_leakage_catches_same_answers_and_sources(self):
        stats = mod.audit([
            row("What's a Pak?", "An accessory.", source="manual", split="train"),
            row("Explain Controller Pak.", "An accessory.", source="manual", split="eval"),
        ])
        self.assertEqual(stats["answers_shared_between_splits"], 1)
        self.assertEqual(stats["source_ids_shared_between_splits"], 1)
        self.assertTrue(mod.gate(stats, 0.02))

    def test_separate_sources_pass(self):
        stats = mod.audit([
            row("What is DOS?", "An operating system.", source="a", split="train"),
            row("What is a cartridge?", "A game medium.", source="b", split="eval"),
        ])
        self.assertEqual(mod.gate(stats, 0.02), [])

    def test_rights_and_temporal_flags(self):
        r = row("Question", "Answer", source="a")
        r["rights_status"] = "restricted"
        r["known_by_date"] = "2004-10-01"
        stats = mod.audit([r])
        self.assertEqual(stats["post_cutoff_known_by_rows"], 1)
        self.assertTrue(any("rights" in v for v in mod.gate(stats, 0.02)))

    def test_invalid_missing_fields_raise(self):
        with self.assertRaisesRegex(ValueError, "missing instruction"):
            mod.audit([{"output": "anything"}])

    def test_seeded_generator_reproducible(self):
        first = mod.audit(mod.generator_rows(10000))
        second = mod.audit(mod.generator_rows(10000))
        self.assertEqual(first, second)
        self.assertEqual(first["unique_exact_examples"], 90)
        self.assertEqual(first["unique_answers"], 19)
        self.assertAlmostEqual(first["exact_duplicate_rate"], 0.991)

    def test_cli_roundtrip(self):
        script = Path(mod.__file__)
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "smoke.jsonl"
            with data.open("w", encoding="utf8") as out:
                out.write(json.dumps(row("Hi", "There", source="s1")) + "\n")
            proc = subprocess.run(
                [sys.executable, "-B", str(script), "--jsonl", str(data), "--strict"],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(json.loads(proc.stdout)["rows"], 1)


if __name__ == "__main__":
    unittest.main()
