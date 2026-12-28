"""Small pairing, abstention, cost and display fixtures for Haidass PC checks."""

import unittest
from itertools import product

from haidass_confirm import combined, load
from haidass_support_review import EXAMPLE, blind, compare_example, known, measure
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
    def test_example_retains_the_calibrated_control_and_costs_twenty_tokens(self):
        cue = CUE.removeprefix("Question: ")
        body = "Sam reads. What does Sam do?"
        original = answer("reads")
        def single():
            return {"x": dict(prompt=CUE+body+"\nAnswer:", arms=dict(
                base=answer("eats"), calibrated=original))}
        prompt = cue + EXAMPLE + body
        sample = dict(id="x", prompt=prompt, prompt_ids=[2]*50, budget=40, mode="chatml",
                      prefix="<|im_start|>user\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n",
                      ids=[5, 36801], text="reads<|im_end|>", terminal_id=36801, end="stop")
        rows = single()
        compare_example(rows, [sample])
        self.assertIs(rows["x"]["arms"]["base"], original)
        self.assertEqual(rows["x"]["arms"]["example"]["prompt"], 50)
        for change in (dict(prompt_ids=[2]*49), dict(prompt=prompt+"?"), dict(id="y")):
            with self.assertRaises(ValueError):
                compare_example(single(), [{**sample, **change}])

    def test_confirmation_questions_and_wordings_are_independent(self):
        panels = []
        for b, a, o, s, r in product(range(8), *([range(2)] * 4)):
            key = f"support-confirm-{b:02d}-{a}-{o}-{s}-{r}"
            panels.append(dict(id=key, base=b, assignment=a, order=o, subject=s, role=r,
                               prompt=key, answer="blue" if s == a ^ r else None))
        questions = [f"v32-e{i:02d}-{f}\tWhat?\taccepted" for i in range(16) for f in "ab"]
        rows = load(panels, questions)
        for k, row in rows.items():
            def visible(text):
                return dict(answer(text), reasoning=0)
            row["arms"] = {"base": visible(row["answer"] or "Unknown"),
                           "calibrated": visible(row["answer"] or "Unknown")}
        rows["v32-e00-b"]["arms"]["calibrated"] = visible("Unknown")
        stats = combined(rows, known(rows, {}))
        self.assertEqual(stats["mixed"]["base"]["complete_situations"], 8)
        self.assertEqual(stats["mixed"]["calibrated"]["switches"], 64)
        self.assertEqual(stats["ordinary"]["calibrated"]["useful"], 31)
        self.assertEqual(stats["ordinary"]["calibrated"]["both"], 15)
        self.assertEqual(stats["ordinary"]["contrasts"]["calibrated_vs_base"]["losses"], ["e00-b"])
        with self.assertRaises(ValueError):
            load(panels, questions[:-1])
        panels[1]["answer"] = "blue"
        with self.assertRaises(ValueError):
            load(panels, questions)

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
