"""Synthetic grading and cost examples. No checkpoints or live prompt data."""
import json
import unittest
from unittest.mock import Mock

from attention_review import PINS, add_klm, capped, public_pair, relocate, results
from haidass_support_review import known
from live_cost import workload
from span_choice_review import compare_placement, summarize as choice_summary
from klm_visitor_review import native, public, record, score


class TestAttentionReview(unittest.TestCase):
    def test_move_filler_preserves_both_facts(self):
        q = dict(qid=(1, 0), assignment=1, order=0, location="far", answer="rice")
        before = dict(q, prompt="A has rice. Filler. More text. B has tea.\nQuestion: A?",
                      klm_prompt=110, arms={"control": {}})
        after = dict(q, prompt="Filler. More text. A has rice. B has tea.\nQuestion: A?", arms={})
        moved = relocate({1: before}, {1: after})[1]
        self.assertNotIn("klm_prompt", moved)
        self.assertEqual(moved["arms"], before["arms"])
        with self.assertRaises(ValueError):
            relocate({1: before}, {1: dict(after, prompt=after["prompt"].replace("tea", "milk"))})
        with self.assertRaises(ValueError):
            relocate({1: before}, {1: dict(after, answer="tea")})
        short = dict(after, prompt="A has rice. B has tea.\nQuestion: A?")
        self.assertEqual(relocate({1: before}, {1: short}, remove=True)[1]["arms"], before["arms"])
        with self.assertRaises(ValueError):
            relocate({1: before}, {1: after}, remove=True)

    def test_fixed_value_and_true_assignment_are_distinct(self):
        rows = {}
        for swap in (0, 1):
            for order in (0, 1):
                for who in (0, 1):
                    rows[swap, order, who] = dict(qid=(0, who), order=order, assignment=swap,
                                                 answer=("rice", "beans")[swap ^ who],
                                                 location=("far", "near")[who ^ order])
        scores = [dict(id=k, position=v["location"], own=-1, competing=-2) for k, v in rows.items()]
        good = choice_summary(rows, scores)
        self.assertEqual((good["both_questions"], good["both_assignments"], good["complete_situations"]),
                         (4, 4, 1))
        for s in scores:
            if rows[s["id"]]["answer"] == "beans":
                s.update(own=-2, competing=-1)
        fixed = choice_summary(rows, scores)
        self.assertEqual((fixed["near"], fixed["far"], fixed["same_key_all_eight"]), (2, 2, 1))
        self.assertEqual((fixed["both_questions"], fixed["question_shift"], fixed["both_assignments"]),
                         (0, 0, 0))
        with self.assertRaises(ValueError):
            choice_summary(rows, scores[:-1])
        control = dict(records=scores, scored=8, continuations=16, panel_sha256=PINS["span"][0])
        relocated = dict(control, panel_sha256=PINS["front"][0],
                         records=[dict(r, position="earlier" if r["position"] == "far" else "later",
                                       own=-1, competing=-2) for r in reversed(scores)])
        result = compare_placement(rows, control, relocated, public=True)
        self.assertEqual(result["front"]["earlier"], 4)
        self.assertEqual(result["placement"]["earlier"]["gains"], 2)
        self.assertEqual(result["placement"]["earlier_minus_later_net"], 0)
        short = dict(relocated, panel_sha256=PINS["short"][0])
        shortened = compare_placement(rows, relocated, short, public=True, remove=True)
        self.assertEqual(shortened["front"], shortened["short"])
        with self.assertRaises(ValueError):
            compare_placement(rows, control, short, public=True, remove=True)
        with self.assertRaises(ValueError):
            compare_placement(rows, control, relocated)
        with self.assertRaises(ValueError):
            compare_placement(rows, control, dict(relocated, records=scores), public=True)
        pins = dict(step=8192, precision="bf16", attention_window="mixed96",
                    export_sha256="export", manifest_sha256="dataset", tokenizer_sha256="tokenizer")
        self.assertEqual(compare_placement(rows, dict(control, **pins), dict(relocated, **pins)), result)
        for k in ("step", "attention_window", "export_sha256"):
            with self.assertRaises(ValueError):
                compare_placement(rows, dict(control, **pins), {**relocated, **pins, k: "other"})

    def test_relocated_arms_use_their_own_original(self):
        rows = {}
        for who in (0, 1):
            for swap in (0, 1):
                for order in (0, 1):
                    good, bad = record(115, 2, "lf", "red"), record(115, 12, "cap", "...")
                    rows[who, swap, order] = dict(qid=(0, who), assignment=swap, order=order,
                                                 location=("far", "near")[who ^ order], family="binding",
                                                 answer="red", arms={"klm-base": good, "s5-mixed": bad,
                                                 "klm-base-front": good, "s5-front": good, "s5-short": bad})
        r = results(rows, known(rows, {}), "klm-base")
        self.assertEqual(r["s5-front"]["placement"]["earlier"]["gains"], 4)
        self.assertEqual(r["klm-base-front"]["placement"]["earlier"]["gains"], 0)
        self.assertEqual(r["s5-short"]["placement_control"], "s5-front")
        self.assertEqual(r["s5-short"]["placement"]["later"]["losses"], 4)

    def test_live_price_counts_cap_and_stop_once(self):
        curve = {"decode_ms": {str(i): i for i in range(1, 129)},
                 "serial_prefill_ms": {"125": 452, "6": 8, "127": 508}}
        # One immediate stop, one failed cap and a stopped hit.
        arms = [record(127, 1, "lf", ""), record(125, 3, "cap", ""), record(6, 2, "eos", "x")]
        cost = workload(arms, curve, 1)
        self.assertEqual(cost["live_max"], 127)
        self.assertEqual(cost["post_prefill_steps"], 3)
        self.assertEqual(cost["serial_prefill_ms"], 968)
        self.assertEqual(cost["decode_ms_per_useful"], 126 + 127 + 7)
        self.assertEqual(cost["serial_ms_per_useful"], 1228)
        self.assertIsNone(workload(arms, curve, 0)["serial_ms_per_useful"])
        with self.assertRaises(ValueError):
            workload([dict(prompt=127, generated=2)], curve, 0)

    def test_resumed_newline_is_kept_in_total_budget(self):
        def score(name, obj):
            path = Mock()
            path.read_bytes.return_value = json.dumps([obj]).encode()
            add_klm(name, [path], rows, "support")
        rows = {"a": {"arms": {}}}
        base = dict(id="a", prompt_ids=[10]*88, ids=[201], end="lf", text="\n", terminal_id=201)
        score("klm-base", base)
        suffix = dict(base, ids=[201, 24, 917], text="\nblue.\n", terminal_id=917, saved_prefix_ids=1)
        score("klm-suffix", suffix)
        answer = rows["a"]["arms"]["klm-suffix"]
        self.assertEqual((answer["generated"], answer["text"], answer["header"]), (3, "blue.", 1))
        for bad in (dict(suffix, prompt_ids=[4]*88), dict(suffix, ids=[28, 24, 917]),
                    dict(suffix, ids=[201] + [24]*39 + [917])):
            with self.assertRaises(ValueError):
                score("klm-suffix", bad)

    def test_haidass_binding_keeps_question_and_drops_only_outer_answer(self):
        text = "Her cup is red. Question: Which color?"
        rows = {"binding-0-x": {"prompt": text.replace(" Question:", "\nQuestion:") + "\nAnswer:", "arms": {}}}
        entry = dict(id="binding-0-x", prompt=text, mode="chatml", prompt_ids=[9]*44,
                     prefix=f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n",
                     budget=84, ids=[16, 36801], end="stop", terminal_id=36801, text="Red<|im_end|>")
        file = Mock()
        file.read_bytes.return_value = json.dumps([entry]).encode()
        public_pair("haidass", file, rows)
        self.assertEqual(rows["binding-0-x"]["arms"]["haidass"]["text"], "Red")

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
        self.assertEqual(full["model"]["location_pair_both"], 1)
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
