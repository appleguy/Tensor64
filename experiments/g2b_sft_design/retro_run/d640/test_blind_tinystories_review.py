import unittest

from experiments.g2b_sft_design.retro_run.d640.blind_tinystories_review import (
    CRITERIA, blind, summarize,
)


class BlindStoryTest(unittest.TestCase):
    def test_unblinding_joins_ratings_not_text_or_order(self):
        panel = [dict(id=str(i), prompt=f"prompt {i}") for i in range(3)]
        a = [dict(**r, text="short", stop="cap") for r in panel]
        b = [dict(**r, text="ends", stop="eos") for r in panel]
        rows, key = blind(a, b[::-1], panel, b"fixed test secret")
        self.assertEqual(set(rows[0]), {"id", "prompt", "A", "B"})
        self.assertNotIn(rows[0]["id"], {"0", "1", "2"})
        review = [{"id": r["id"], **{
            col: {c: r[col] == "ends" for c in CRITERIA} for col in "AB"
        }} for r in rows]
        result = summarize(key, review[::-1])
        self.assertEqual(result["criteria"]["all_four"]["continued"], 3)
        self.assertEqual(result["criteria"]["all_four"]["delta"], 1)
        self.assertEqual(result["stop_counts"]["parent"]["cap"], 3)
        with self.assertRaises(ValueError):
            summarize(key, review[:-1])
        with self.assertRaises(ValueError):
            blind(a, b[:-1], panel, b"test")
        b[0]["prompt"] = "mutated"
        with self.assertRaises(ValueError):
            blind(a, b, panel, b"test")
