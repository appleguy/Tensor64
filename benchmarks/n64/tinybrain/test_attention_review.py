"""Synthetic grading and cost examples. No checkpoints or live prompt data."""
import unittest

from attention_review import capped, results
from haidass_support_review import known
from klm_visitor_review import native, public, record, score


class TestAttentionReview(unittest.TestCase):
    def test_full_and_short_keep_misses_and_reprice_decisions(self):
        rows = {}
        for swap in (0, 1):
            for order in (0, 1):
                original = dict(record(61, 45, "eos", "Unknown" if swap else "red"), reasoning=41)
                changed = record(62, 6, "eos", "red")
                rows[swap, order] = dict(qid=(0, 0, 0), assignment=swap, order=order,
                                         location=("far", "near")[order], family="mixed",
                                         answer=None if swap else "red",
                                         arms={"model": original, "ctrl": changed})
        notes = known(rows, {((1, o), True, "red"): "V" for o in range(2)})
        full = results(rows, notes, "ctrl")
        self.assertEqual(full["model"]["switches"], 2)
        self.assertEqual(full["model"]["complete_questions"], 1)
        self.assertEqual(full["model"]["total_per_useful"], 212)
        self.assertEqual(full["ctrl"]["absent_far_V"], 1)
        self.assertEqual(len(full["model"]["declines_gains"]), 2)
        self.assertEqual(len(full["model"]["removed_claims"]), 2)
        flip = results(rows, notes, "model")
        self.assertEqual(flip["ctrl"]["new_claims_by_previous_grade"], {"D": 2})
        short = capped(rows, 40)
        stats = results(short, known(short, notes), "ctrl")
        self.assertEqual(stats["model"]["caps"], 4)
        self.assertEqual(results(short, known(short, notes), "model")["ctrl"]
                         ["new_claims_by_previous_grade"], {"T": 2})
        self.assertEqual(stats["model"]["reasoning"], 160)
        self.assertIsNone(stats["model"]["total_per_useful"])
        self.assertEqual(stats["ctrl"], full["ctrl"])

    def test_public_merged_lf_and_end_token(self):
        r = dict(mode="base", ids=[32, 917], terminal_id=917, end="lf",
                 prompt_ids=[5, 8], text="bird.\n")
        self.assertEqual(public(r)["text"], "bird.")
        with self.assertRaises(ValueError):
            public(r, cap=1)
        chat = dict(r, mode="chat", ids=[32, 917, 5, 4097], text="bird.\nnext<|im_end|>",
                    end="eos", terminal_id=4097)
        self.assertEqual(public(chat)["generated"], 4)
        self.assertEqual(public(chat, first_line=True)["generated"], 2)
        with self.assertRaises(ValueError):
            public(dict(r, ids=[917, 32]))
        with self.assertRaises(ValueError):
            public(dict(chat, ids=[32, 2, 4097]))

    def test_native_pair_includes_failed_cost_and_stop(self):
        r = dict(prompt="Question: q\nAnswer:", stop=201, reason="lf", tokens=[8],
                 text="t", length=2, prompt_tokens=55)
        a = native(r, "q")
        with self.assertRaises(ValueError):
            native(dict(r, length=1), "q")
        b = record(45, 40, "cap", "t")
        rows = {"v32-m01-a": {"arms": {"a": a}}, "v32-m01-b": {"arms": {"a": b}}}
        run = score(rows, {("v32-m01-a", True, "t"): True})["a"]
        self.assertEqual((run["useful"], run["both"], run["caps"]), (1, 0, 1))
        self.assertEqual(run["positions_per_useful"], 142)
        self.assertEqual(run["by_task"]["m"], 1)
