"""Small pairing, abstention, cost and display fixtures for Haidass PC checks."""

import unittest
from itertools import product

from haidass_support_review import blind, known, measure
from sentence_deletion import variants
from sentence_review import CUE


def answer(text, stop=True):
    return dict(prompt=30, generated=5, stop=stop, header=3, text=text)


def miniature():
    rows = {}
    for family in ("mixed", "binding"):
        for order, assignment in product(range(2), repeat=2):
            key = f"{family}-{order}-{assignment}"
            supported = family == "binding" or not assignment
            correct = "blue" if supported else "Unknown"
            rows[key] = dict(family=family, qid=(0, 0), order=order, assignment=assignment,
                             answer=correct if supported else None,
                             arms=dict(base=answer("blue"), body32=answer("Unknown"),
                                       updated=answer(correct)))
    return rows


class SupportTest(unittest.TestCase):
    def test_switch_requires_answer_and_decline_in_both_orders(self):
        rows = miniature()
        labels = known(rows, {})
        labels = blind(rows, labels, {"mixed-0-1": "V", "mixed-1-1": "V"})
        result = measure(rows, labels)
        mixed = result["mixed"]
        self.assertEqual(mixed["base"]["claims"], 2)
        self.assertEqual(mixed["body32"]["false_declines"], 2)
        self.assertEqual(mixed["body32"]["switches"], 0)
        self.assertEqual(mixed["updated"]["switches"], 2)
        self.assertEqual(mixed["updated"]["complete_questions"], 1)
        self.assertEqual(mixed["updated"]["complete_situations"], 0)
        self.assertEqual(mixed["updated"]["total_per_useful"], 70)
        self.assertEqual(mixed["updated"]["total_per_success"], 35)
        self.assertIsNone(mixed["body32"]["total_per_useful"])
        rows["mixed-0-0"]["arms"]["updated"] = answer("blue", False)
        labels = known(rows, labels)
        mixed = measure(rows, labels)["mixed"]
        self.assertEqual(mixed["updated"]["switches"], 1)
        self.assertEqual(mixed["updated"]["complete_questions"], 0)

    def test_guard_unsupported_and_incomplete_grades(self):
        rows = miniature()
        with self.assertRaises(ValueError):
            blind(rows, known(rows, {}), {"mixed-0-1": "G", "mixed-1-1": "V"})
        with self.assertRaises(ValueError):
            blind(rows, known(rows, {}), {"mixed-0-1": "VE", "mixed-1-1": "V"})

    def test_incremental_same_reply_preserves_prior_grade(self):
        rows = miniature()
        old = blind(rows, known(rows, {}), {"mixed-0-1": "E", "mixed-1-1": "V"})
        for row in rows.values():
            row["arms"]["next"] = answer("blue")
        result = measure(rows, blind(rows, known(rows, old), {}))
        self.assertEqual(result["mixed"]["next"]["claims"], 1)
        self.assertEqual(result["mixed"]["next"]["unsupported_other"], 1)

    def test_deletion_changes_only_visible_fact(self):
        original = []
        for i, who, swap in product(range(16), range(2), range(2)):
            colors = ("blue", "red")[:: -1 if swap else 1]
            first = f"Pat{i} holds {colors[0]}."
            second = f"Sam{i} holds {colors[1]}."
            person = ("Pat", "Sam")[who]
            question = f"What does {person}{i} hold?"
            original.append(dict(id=str(len(original)), context=i, subject=who, swap=swap,
                                 prompt=f"{CUE}{first} {second} {question}\nAnswer:",
                                 answer=colors[who], foil=colors[1 - who]))
        cut = list(variants(original))
        self.assertEqual(len(cut), 128)
        self.assertEqual(sum(r["answer"] is None for r in cut), 64)
        self.assertEqual(cut[0]["prompt"], CUE + "Pat0 holds blue. What does Pat0 hold?\nAnswer:")
        self.assertEqual(cut[1]["prompt"], CUE + "Sam0 holds red. What does Pat0 hold?\nAnswer:")
        self.assertIsNone(cut[1]["answer"])
        self.assertIsNone(cut[4]["answer"])
        self.assertEqual(cut[5]["answer"], "red")
        original[0]["answer"] = "red"
        with self.assertRaises(ValueError):
            list(variants(original))


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
