"""Visitor scoring tests, using only made-up prompts and replies."""
import unittest
from unittest.mock import Mock

from visitor_review import affine, combine, dense, direct, summarize
from weight_review import blinded, labels


class VisitorReview(unittest.TestCase):
    def test_only_affected_openers_with_identical_prompts(self):
        a, b = dict(first=13, input_ids=[2, 3]), dict(first=8, input_ids=[3, 4])
        old = {"X": a, "Y": b}
        new = {"X": dict(a, first=9)}
        self.assertEqual(direct(old, new), {**new, "Y": b})
        for bad in ({}, {"X": a}, {"X": b}, {**new, "Y": b}):
            with self.assertRaises(ValueError):
                direct(old, bad)

    def test_affine_counts_reasoning_even_at_a_limit(self):
        source = Mock()
        a = b"<think>test</think>"
        b = b"<think>test"
        source.read_text.return_value = (
            f"PROMPT\tA\t4,5\nOUT\tA\t2,8,7\t{a.hex()}7869\nBYTES\tA\t{len(a)}\t2\t0\n"
            f"OUT\tB\t2\t{b.hex()}\nBYTES\tB\t{len(b)}\nPROMPT\tB\t4,5\n")
        rows = affine(source)
        self.assertEqual(rows["A"]["reasoning"], 1)
        self.assertTrue(rows["A"]["stop"])
        self.assertEqual(rows["B"]["reasoning"], 1)
        self.assertFalse(rows["B"]["stop"])
        source.read_text.return_value += "PROMPT\tA\t4,5\n"
        with self.assertRaises(ValueError):
            affine(source)

    def test_chat_header_is_charged_and_rubric_is_not_part_of_prompt(self):
        row = dict(id="r", prompt="Hi", prefix="<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
                   ids=[27179, 1938, 26, 123, 36801], prompt_ids=[3, 4], mode="chatml",
                   text="Final answer: Hi<|im_end|>", terminal_id=36801, end="stop", budget=126)
        result = dense([row], {"r": "Hi"})["r"]
        self.assertEqual((result["generated"], result["header"], result["text"].strip()), (5, 3, "Hi"))
        for change in (dict(prompt="Bye"), dict(budget=128), dict(terminal_id=0)):
            with self.assertRaises(ValueError):
                dense([dict(row, **change)], {"r": "Hi"})

    def test_pair_and_cost_include_failures(self):
        def reply(text, n, stop=True):
            return dict(text=text, prompt=10, generated=n, stop=stop, reasoning=0, header=0)
        panel = {"m-a": ("Q", "R"), "m-b": ("Q2", "R")}
        a = {"m-a": reply("Yes", 3), "m-b": reply("Yes", 118, False)}
        b = {"m-a": reply("Yes", 3), "m-b": reply("Yes", 6)}
        rows = combine(panel, {"one": a, "two": b})
        self.assertEqual(len(list(blinded(rows))), 3)
        lookup = labels(rows, {"m-a": "A", "m-b": "AB"})
        scores = summarize(rows, lookup)
        self.assertEqual(scores["one"]["positions_per_useful"], 141)
        self.assertEqual(scores["one"]["caps"], 1)
        self.assertEqual(scores["one"]["both"], 0)
        self.assertEqual(scores["two"]["both"], 1)
        self.assertEqual(scores["contrasts"]["two_vs_one"]["both_gains"], ["m"])
        changed = combine(panel, {"three": {**b, "m-b": reply("No", 4)}})
        self.assertEqual([k for k, *_ in blinded(changed, lookup)], ["m-b"])
        for n in (117, 119):
            with self.assertRaises(ValueError):
                combine(panel, {"one": {**a, "m-b": reply("No", n, False)}})

    def test_reuse_across_weights_then_cache(self):
        def answer(text):
            return dict(prompt=4, generated=2, reasoning=0, header=0, text=text, stop=True)
        panel = {"r-a": ("A", "x"), "r-b": ("B", "y")}
        arms = {"fp": {"r-a": answer("x"), "r-b": answer("oops")}}
        lookup = labels(combine(panel, arms), {"r-a": "A", "r-b": ""})
        arms["low"] = {"r-a": answer("x"), "r-b": answer("y")}
        lookup.update(labels(combine(panel, arms), {"r-b": "A"}, lookup))
        arms["kv"] = {"r-a": answer("wrong"), "r-b": answer("y")}
        rows = combine(panel, arms)
        self.assertEqual([(k, text) for k, _, _, text, _ in blinded(rows, lookup)],
                         [("r-a", "wrong")])
        lookup.update(labels(rows, {"r-a": ""}, lookup))
        stats = summarize(rows, lookup)
        self.assertEqual(stats["contrasts"]["kv_vs_low"]["losses"], ["r-a"])
        self.assertEqual(stats["low"]["both"], 1)
        self.assertEqual(stats["kv"]["both"], 0)


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
