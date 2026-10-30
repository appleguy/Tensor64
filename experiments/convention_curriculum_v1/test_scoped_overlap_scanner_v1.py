#!/usr/bin/env python3
"""Overlap scanner regressions: short answers are not long-text matches."""
import unittest
from audit_scoped_selection_overlap_v1 import exact_subspan,words,shingles


class OverlapScannerTests(unittest.TestCase):
    def test_one_word_answer_inside_large_text_is_not_an_exact_subspan(self):
        self.assertFalse(exact_subspan(words("Jupiter."), "the huge planet jupiter is visible"))

    def test_one_word_exact_document_is_a_match(self):
        self.assertTrue(exact_subspan(words("Jupiter"),"jupiter"))

    def test_phrase_subspan_requires_four_words(self):
        self.assertFalse(exact_subspan(words("a gas giant"),"jupiter is a gas giant in space"))
        self.assertTrue(exact_subspan(words("jupiter is a gas giant"),"jupiter is a gas giant in space"))

    def test_sixgram_overlap_is_not_misclassified_when_short(self):
        self.assertFalse(shingles(words("They are meteors."),6))
        self.assertTrue(shingles(words("The original controller needs an optional Rumble Pak."),6))

    def test_nfkc_normalization(self):
        self.assertEqual(words("MOON  PHASES"),words("moon phases"))


if __name__=="__main__":
    unittest.main()
