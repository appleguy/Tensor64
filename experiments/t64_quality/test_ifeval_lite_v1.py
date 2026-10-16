import json
import unittest
from pathlib import Path

from experiments.t64_quality import ifeval_lite_v1 as L

FIX = Path(__file__).with_name("ifeval_en_lite_120_v1.jsonl")


class T(unittest.TestCase):
    def test_fixture_shape(self):
        items = [json.loads(l) for l in FIX.open()]
        self.assertEqual(len(items), 120)
        self.assertEqual(len({i["id"] for i in items}), 120)
        for i in items:
            self.assertTrue(set(i["instruction_id_list"]) <= L.SUPPORTED)
            self.assertTrue(all(ord(c) < 128 for c in i["prompt"]) and "http" not in i["prompt"])
            self.assertLessEqual(len(i["prompt"].split()), 70)

    def test_checkers(self):
        c = L.check_one
        self.assertTrue(c("punctuation:no_comma", {}, "", "a b c."))
        self.assertFalse(c("punctuation:no_comma", {}, "", "a, b"))
        self.assertTrue(c("change_case:english_lowercase", {}, "", "all lower."))
        self.assertFalse(c("change_case:english_lowercase", {}, "", "Not lower"))
        self.assertTrue(c("length_constraints:number_words", {"relation": "less than", "num_words": 5}, "", "one two three"))
        self.assertFalse(c("length_constraints:number_words", {"relation": "at least", "num_words": 5}, "", "one two"))
        self.assertTrue(c("detectable_format:title", {}, "", "<<My Title>>\nbody"))
        self.assertTrue(c("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "", "*a* and *b*"))
        self.assertTrue(c("startend:end_checker", {"end_phrase": "Any other questions?"}, "", "Done. Any other questions?"))
        self.assertTrue(c("detectable_content:postscript", {"postscript_marker": "P.S."}, "", "text\nP.S. more"))
        self.assertTrue(c("combination:two_responses", {}, "", "one******two"))
        self.assertFalse(c("combination:two_responses", {}, "", "same******same"))
        self.assertTrue(c("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "", "all good"))

    def test_loose_and_summary(self):
        item = {"prompt": "p", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
        sc = L.score(item, "Sure here it is:\nall lower text")
        self.assertEqual(sc["strict"], [False]); self.assertEqual(sc["loose"], [True])
        s = L.summarize([item, item], ["all lower", "NOPE"])
        self.assertEqual(s["prompt_strict"], 0.5)

if __name__ == "__main__":
    unittest.main()
