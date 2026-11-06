#!/usr/bin/env python3
"""Tests for deterministic phrase and source-overlap audit (T-72 / SCO-827).

CPU-only, deterministic. Tests exercise:
1. Exact duplicate detection
2. Same source, different text
3. Phrase overlap (word 3-grams)
4. Disjoint source
5. Unicode text
6. Empty text
7. Unknown provenance (must remain UNKNOWN, never DISJOINT)
8. Deliberately contaminated candidate detection
9. Determinism: byte-identical JSON twice
10. Reproduction/smoke check on the 75-row diagnostic curriculum panel
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from phrase_overlap import (
    DEFAULT_COVERAGE_BINS,
    CandidateUnit,
    FitIndex,
    audit_candidate,
    filter_by_abi,
    normalize_words,
    parse_candidate_rows,
)


class TestPhraseOverlap(unittest.TestCase):
    def setUp(self):
        # Create a small synthetic fit index for unit tests
        self.fit = FitIndex(
            train_sources={"train-source-alpha", "smol-magpie-ultra-short"},
            dev_sources={"dev-source-beta", "openhermes-50k"},
        )
        # Add canonical training texts
        self.fit.add_text("The Nintendo sixty four console transfers blocks of data using DMA.")
        self.fit.add_text("Reality Signal Processor executes small vector arithmetic kernels.")
        self.fit.add_text("SummerCart sixty four provides high speed SDRAM cartridge streaming.")

    def test_word_normalization(self):
        # Checks study.py regex behavior
        text = "Don't stop! The N64's processor... running at 93.75 MHz."
        words = normalize_words(text)
        self.assertEqual(words, ["don't", "stop", "the", "n", "s", "processor", "running", "at", "mhz"])

    def test_exact_duplicate(self):
        unit = CandidateUnit(
            unit_id="u1",
            row_id="r1",
            role="assistant",
            text="The Nintendo sixty four console transfers blocks of data using DMA.",
            source="train-source-alpha",
        )
        res = unit.evaluate(self.fit)
        self.assertTrue(res["exact_text_overlap"])
        self.assertEqual(res["source_group_overlap"], "OVERLAP")
        self.assertEqual(res["word_3gram_coverage"], 1.0)
        self.assertEqual(res["utf8_bytes"], len(unit.text.encode("utf-8")))
        self.assertEqual(res["utf8_bytes"], 67)

    def test_same_source_different_text(self):
        unit = CandidateUnit(
            unit_id="u2",
            row_id="r2",
            role="assistant",
            text="Completely new text with words never before seen anywhere in the fit corpus.",
            source="train-source-alpha",
        )
        res = unit.evaluate(self.fit)
        self.assertFalse(res["exact_text_overlap"])
        self.assertEqual(res["source_group_overlap"], "OVERLAP")
        self.assertEqual(res["word_3gram_coverage"], 0.0)

    def test_phrase_overlap(self):
        # Text shares "Nintendo sixty four" and "using DMA" with fit, but is otherwise new
        unit = CandidateUnit(
            unit_id="u3",
            row_id="r3",
            role="assistant",
            text="A Nintendo sixty four device reads assets from memory using DMA channels.",
            source="dev-source-beta",
        )
        res = unit.evaluate(self.fit)
        self.assertFalse(res["exact_text_overlap"])
        self.assertEqual(res["source_group_overlap"], "DISJOINT")
        self.assertGreater(res["word_3gram_coverage"], 0.0)
        self.assertLess(res["word_3gram_coverage"], 1.0)

    def test_disjoint_source(self):
        unit = CandidateUnit(
            unit_id="u4",
            row_id="r4",
            role="user",
            text="An independent prompt about cooking recipes and kitchen tools.",
            source="dev-source-beta",
        )
        res = unit.evaluate(self.fit)
        self.assertEqual(res["source_group_overlap"], "DISJOINT")
        self.assertFalse(res["exact_text_overlap"])
        self.assertEqual(res["word_3gram_coverage"], 0.0)

    def test_unicode(self):
        # Multibyte UTF-8: café (5B), 你好 (6B), 🌍 (4B)
        text = "café 你好 🌍"
        unit = CandidateUnit(
            unit_id="u5",
            row_id="r5",
            role="assistant",
            text=text,
            source="dev-source-beta",
        )
        res = unit.evaluate(self.fit)
        expected_bytes = len(text.encode("utf-8"))
        self.assertEqual(res["utf8_bytes"], expected_bytes)
        self.assertEqual(res["utf8_bytes"], 17)
        self.assertFalse(res["exact_text_overlap"])

    def test_empty_text(self):
        unit = CandidateUnit(
            unit_id="u6",
            row_id="r6",
            role="assistant",
            text="",
            source="train-source-alpha",
        )
        res = unit.evaluate(self.fit)
        self.assertEqual(res["utf8_bytes"], 0)
        self.assertEqual(res["word_count"], 0)
        self.assertEqual(res["word_3gram_occurrences"], 0)
        self.assertIsNone(res["word_3gram_coverage"])
        self.assertFalse(res["exact_text_overlap"])

    def test_unknown_provenance(self):
        # Crucial requirement: missing or unknown source must remain UNKNOWN, never DISJOINT.
        unit_missing = CandidateUnit(
            unit_id="u7a",
            row_id="r7a",
            role="assistant",
            text="Unattributed text with unknown origins.",
            source=None,
        )
        res_missing = unit_missing.evaluate(self.fit)
        self.assertEqual(res_missing["source_group_overlap"], "UNKNOWN")

        unit_unrecognized = CandidateUnit(
            unit_id="u7b",
            row_id="r7b",
            role="assistant",
            text="Unattributed text with an unregistered vendor name.",
            source="unregistered-external-source",
        )
        res_unreg = unit_unrecognized.evaluate(self.fit)
        self.assertEqual(res_unreg["source_group_overlap"], "UNKNOWN")

    def test_deliberate_contamination(self):
        clean_rows = [
            {"id": "c1", "source": "dev-source-beta", "role": "assistant",
             "text": "Clean row discussing botany and forest ecology without overlaps."},
        ]
        clean_report = audit_candidate(clean_rows, self.fit)
        self.assertFalse(clean_report["contamination"]["contaminated"])

        contaminated_rows = [
            # Injected exact copy of fit text
            {"id": "bad1", "source": "train-source-alpha", "role": "assistant",
             "text": "The Nintendo sixty four console transfers blocks of data using DMA."},
        ]
        dirty_report = audit_candidate(contaminated_rows, self.fit)
        self.assertTrue(dirty_report["contamination"]["contaminated"])
        self.assertTrue(any("exact_duplicate_detected" in r for r in dirty_report["contamination"]["reasons"]))

    def test_determinism_byte_identical(self):
        rows = [
            {"id": "r1", "source": "train-source-alpha", "prompt": "Prompt 1", "illustrative_reference": "Ref 1"},
            {"id": "r2", "source": "dev-source-beta", "prompt": "Prompt 2 with unicode café", "illustrative_reference": "Ref 2"},
            {"id": "r3", "source": None, "prompt": "Unknown source prompt", "illustrative_reference": ""},
        ]
        report1 = audit_candidate(rows, self.fit)
        report2 = audit_candidate(rows, self.fit)

        json1 = json.dumps(report1, indent=2, sort_keys=True) + "\n"
        json2 = json.dumps(report2, indent=2, sort_keys=True) + "\n"
        self.assertEqual(json1, json2)

    def test_smoke_check_75_row_panel(self):
        panel_path = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1/tokenizer_lab_v1/TENSOR64_UTF8_CURRICULUM_V1.jsonl")
        fit_path = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/headrank_english_tokenizer_20261103_study_v2/source-inputs/plain_ascii_core_CANDIDATE_ONLY.jsonl")
        abi_path = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64/missions/headrank-english-tokenizer-20261103/study-v2/tokenizer/candidate_abi_v1.json")

        if not panel_path.exists() or not fit_path.exists() or not abi_path.exists():
            self.skipTest("Private fit corpus or curriculum panel not available in this environment")

        with panel_path.open("r", encoding="utf-8") as f:
            candidate_rows = [json.loads(line) for line in f if line.strip()]

        admitted_ids = filter_by_abi(candidate_rows, abi_path)
        self.assertEqual(len(admitted_ids), 75)

        fit = FitIndex.from_corpus_jsonl(fit_path)
        report = audit_candidate(candidate_rows, fit, admitted_ids=admitted_ids)

        pooled = report["summary"]["pooled"]
        # 75 admitted rows with prompt and reference = 150 units, 11451 bytes
        self.assertEqual(pooled["units"], 150)
        self.assertEqual(pooled["bytes"], 11451)
        self.assertEqual(pooled["word_3gram_occurrences"], 1549)
        self.assertEqual(pooled["word_3gram_occurrences_in_fit"], 112)
        self.assertAlmostEqual(pooled["word_3gram_coverage"], 0.072305, places=5)

        # 0 exact text duplicates against fit corpus
        self.assertEqual(pooled["exact_text_overlap_count"], 0)

        # Verify bin 0 (< 0.12)
        bin0 = pooled["coverage_bins"][0]
        self.assertLess(bin0["coverage_hi"], 0.13)
        self.assertEqual(bin0["exact_text_overlap_count"], 0)


if __name__ == "__main__":
    unittest.main()
