"""Constructed cases for the paired 128-token PC comparisons."""

import unittest
from itertools import product

from confirm_dense import compare
from placement_review import BINDING, EXPORTS, PANELS, measure, obvious, read_native
from sentence_review import CUE, render, sentences
from visitor_review import dense


def example_panel():
    panels, scores = [], []
    for test, order in PANELS:
        for c, q, s in product(range(16), range(2), range(2)):
            a, b = ("blue pen", "red pen")[:: -1 if q ^ s else 1]
            panels.append(dict(id=f"case{c}-{q}-{s}", answer=a, foil=b, kind="subject",
                               subject=q, context=c, swap=s, prompt=f"{test} {order} {a} {b}"))
    for export in EXPORTS.values():
        for i, pin in enumerate(PANELS.values()):
            rows = [dict(r, stop=2, prompt_tokens=16, text=" " + r["answer"], length=2, tokens=[4])
                    for r in panels[i * 64:(i + 1) * 64]]
            scores.append(dict(export_sha256=export, panel_sha256=pin, cap=40,
                               precision="bf16", step=128, records=rows))
    return panels, scores


class PlacementTest(unittest.TestCase):
    def test_four_cells_per_question_eight_per_situation(self):
        rows = read_native(*example_panel())
        case = rows["case0-1-0-0"]
        case["arms"]["first_first"]["text"] = case["foil"]
        case["arms"]["last_first"]["stop"] = False
        result = measure(rows, obvious(rows))
        clean = result["stats"]["last_last"]
        self.assertEqual((clean["questions"], clean["bases"]), (32, 16))
        for name in ("first_first", "last_first"):
            stats = result["stats"][name]
            self.assertEqual((stats["questions"], stats["bases"]), (31, 15))
        self.assertEqual(result["stats"]["first_first"]["repeated"], 1)
        self.assertEqual(result["stats"]["last_first"]["caps"], 1)
        self.assertEqual(result["contrasts"]["first_first_vs_first_last"]["base_losses"], [0])

    def test_reject_wrong_arm_or_assignment(self):
        for change in ("model", "order", "text", "length", "budget"):
            panels, scores = example_panel()
            r = scores[-1]["records"][0]
            if change == "model":
                scores[-1]["export_sha256"] = EXPORTS["last"]
            elif change == "order":
                scores[-1] = scores[-2]
            elif change == "text":
                r["prompt"] = "other"
            elif change == "budget":
                r["prompt_tokens"] = 89
            else:
                r["length"] = 3
            with self.assertRaises(ValueError):
                read_native(panels, scores)

    def test_exact_key_only_and_failure_to_stop(self):
        rows = read_native(*example_panel())
        k = "case1-0-0-1"
        row = rows[k]
        row["arms"]["first_first"]["text"] = "Blue pen."
        row["arms"]["last_first"]["text"] = "red pen"
        row["arms"]["first_last"]["text"] = "both blue pen and red pen"
        row["arms"]["last_last"]["stop"] = False
        known = obvious(rows)
        self.assertTrue(known[k, True, "Blue pen."])
        self.assertFalse(known[k, True, "red pen"])
        self.assertFalse(known[k, False, "blue pen"])
        self.assertNotIn((k, True, "both blue pen and red pen"), known)

    def test_incremental_binding_uses_both_orders_and_no_first_prompts(self):
        panels, native = example_panel()
        scores = [dict(x, export_sha256=export) for export in BINDING.values() for x in native[:2]]
        rows = read_native(panels, scores, binding=True)
        self.assertEqual(len(rows), 128)
        self.assertEqual(set(next(iter(rows.values()))["arms"]), {"crossed_last", "grouped_last"})

    def test_dense_separate_cap(self):
        row = dict(id="a", prompt="Q", mode="chatml", budget=40, prompt_ids=[1]*88,
                   prefix="<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n",
                   ids=[5, 36801], text="x<|im_end|>", end="stop", terminal_id=36801)
        self.assertTrue(dense([row], {"a": "Q"}, max_new=40)["a"]["stop"])
        for change in (dict(prompt_ids=[1]*89), dict(ids=[2]*40+[36801]), dict(budget=39)):
            with self.assertRaises(ValueError):
                dense([dict(row, **change)], {"a": "Q"}, max_new=40)


class SentenceTest(unittest.TestCase):
    def test_reader_sees_selected_sentence_in_supplied_order(self):
        a, b = "Pia has blue ink.", "Lea has red ink."
        for order in (0, 1):
            x, y = (a, b) if not order else (b, a)
            options, q = sentences(CUE + f"{x} {y} What does Pia have?\nAnswer:")
            self.assertEqual(q, "What does Pia have?")
            for i in (0, 1):
                out = render(dict(text=f" {i + 1}", stop=True), options, order)
                self.assertTrue(out["valid"])
                self.assertEqual(out["text"], (x, y)[i])
                self.assertEqual(out["right"], out["text"] == a)

    def test_no_inferred_or_unstopped_index(self):
        for value, stopped in (("1.", True), ("2", False), ("0", True), ("1 or 2", True)):
            out = render(dict(text=value, stop=stopped), ("A.", "B."), 0)
            self.assertEqual((out["text"], out["valid"], out["right"]), ("", False, False))

    def test_refuse_more_than_two_sentences(self):
        with self.assertRaises(ValueError):
            sentences(CUE + "A. B. C. Which one?\nAnswer:")


class ConfirmTest(unittest.TestCase):
    def test_stems_caps_and_matched_hits(self):
        rows, grades = {}, {}
        for k in ("F005a", "F005b", "E257a", "E257b"):
            arm = dict(prompt=12, generated=3, stop=True, text="yes")
            answer = dict(arm, stop=False, generated=116) if k == "E257b" else arm
            rows[k] = {"arms": {"v8": arm, "dense": answer}}
            grades[k, True, "yes"] = True
        result = compare(rows, grades)
        self.assertEqual(result["dense"]["E_both"], 0)
        self.assertEqual(result["dense"]["F_both"], 1)
        self.assertEqual(result["dense"]["Eb_caps"], 1)
        self.assertEqual(result["dense"]["positions"], 173)
        self.assertIsNone(result["dense"]["Eb_positions_per_useful"])
        self.assertEqual(result["losses"], ["E257b"])


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
