import copy
import unittest
from itertools import combinations

from teacher_choice_audit import TEACHERS, bind_packet, metric, validate_verdicts


def verdict(winner):
    return dict(winner=winner, judge_model="judge",
                **{f"{s}_{f}": True for s in "ab" for f in ("fluent", "on_topic", "clean_end")})


class AuditTest(unittest.TestCase):
    def test_position_balancing_not_pooled_raw_margin(self):
        key = {str(i): dict(A="ling", B="nemotron") for i in range(3)}
        key["3"] = dict(A="nemotron", B="ling")
        v = {i: verdict("A") for i in key}
        m = metric(v, key, list(key))["matchups"]["ling vs nemotron"]
        self.assertEqual(m["wins_plus_losses_plus_ties"], {"ling": 3, "nemotron": 1})
        self.assertEqual(m["side_balanced_first_teacher_minus_second_pp"], 0)

    def test_strict_boolean_and_known_judge(self):
        k = {"row": {}}
        validate_verdicts({"row": verdict("tie")}, k, "judge")
        for bad in (dict(a_fluent="false"), dict(winner="bad"), dict(judge_model="other")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_verdicts({"row": verdict("A") | bad}, k, "judge")

    def test_common_prompts_and_answers_bound(self):
        raw = {name: {"id": dict(prompt="Question", answer=name)} for name in TEACHERS}
        pack = {}
        key = {}
        for i, (a, b) in enumerate(combinations(TEACHERS, 2)):
            key[i] = dict(prompt_id="id", A=a, B=b)
            pack[i] = dict(prompt_id="id", answer_A=a, answer_B=b,
                           question="Question", context="", reference=None)
        self.assertEqual(len(bind_packet(pack, key, raw)), 1)
        changed = copy.deepcopy(raw)
        changed["lfm3"]["id"]["prompt"] = "Other question"
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            bind_packet(pack, key, changed)
        pack[0]["answer_A"] = "Not the saved answer"
        with self.assertRaisesRegex(ValueError, "not bound"):
            bind_packet(pack, key, raw)
