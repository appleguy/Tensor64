"""Independent fixtures for a bounded V8 arithmetic comparison."""
import unittest
from unittest.mock import MagicMock, Mock, patch

from weight_affine_review import parse_route, read_tsv, review_set, route_rows, score_answers
from weight_affine import read_requests


def reply(text, stop=True, token=4):
    return {"ids": [token, 7 if stop else token], "stop": stop, "text": text}


def paired(native, affine, panel="open"):
    return {"panel": panel, "arms": {"native": native, "affine": affine}}


class AffineReview(unittest.TestCase):
    def test_fresh_request_input_omits_rubric(self):
        self.assertEqual(read_requests("T-1\tWhat's open?\tSecret label\n"), {"T-1": "What's open?"})
        for bad in ("", "q\t?\n", "q\t?\t1\nq\t!\t2", "a b\t?\t1", "q\t\t1"):
            with self.assertRaises(ValueError):
                read_requests(bad)

    def test_prompt_and_decode_positions(self):
        directory = MagicMock()
        single = ",".join(["19,3,0,13"] * 12)
        prompt = ",".join([single] * 3)
        source = directory.parent / "routes" / "routes.tsv"
        source.read_text.return_value = "\n".join(
            f"STEP\tq\t4\t{mode}\t{i}\t{token}\t{pred}\t{route}"
            for mode in ("matched", "free")
            for i, token, pred, route in ((0, 22, 4, prompt), (1, 4, 7, single))
        )
        answers = {key: reply("answer") for key in ("Rm-q", "Rf-q")}
        steps = {(key, i): value for key in answers
                 for i, value in enumerate(((4, prompt), (7, single)))}
        with patch("weight_affine_review.BASE", ("q",)), \
             patch("weight_affine_review.panel", return_value=({"q": {"prompt": [20, 21, 22]}}, {})), \
             patch("weight_affine_review.read_tsv", return_value=(answers, steps, [(1, 1, 0, 0, 0)])):
            _, counts = route_rows(directory)
        for stage, expected in (("prefill", (1, 3, 36)), ("decode", (1, 1, 12))):
            self.assertEqual(tuple(counts[stage + "_" + k] for k in ("steps", "tokens", "layers")), expected)

    def test_ordered_experts_validate_each_token(self):
        raw = ",".join(["19,3,0,13"] * 24)
        self.assertEqual(parse_route(raw, 2)[-1], (19, 3, 0, 13))
        for malformed in (raw.split(",", 1)[1], raw.replace("19", "24", 1),
                          raw.replace("19", "13", 1)):
            with self.assertRaises(ValueError):
                parse_route(malformed, 2)
        with self.assertRaises(ValueError):
            parse_route(raw, 1)

    def test_parse_workers_and_both_stop_ids(self):
        stream = Mock()
        stream.read_text.return_value = ("OUT\tA-a\t15,7\t616263\nSTAT\t20\t400\t90\t1e-7\t1e-5\n"
                                         "OUT\tA-b\t1\t\nOUT\tA-c\t15,10\t41\nSTAT\t10\t100\t5\t0\t0\n")
        answers, _, stats = read_tsv(stream)
        self.assertEqual(answers["A-a"]["text"], "abc")
        self.assertTrue(answers["A-a"]["stop"])
        self.assertTrue(answers["A-b"]["stop"])
        self.assertFalse(answers["A-c"]["stop"])
        self.assertEqual(sum(row[1] for row in stats), 500)

    def test_stop_and_final_define_reuse(self):
        rows = {"a": paired(reply("right"), reply("<think>x</think>right", token=5)),
                "b": paired(reply("right"), reply("right", stop=False)),
                "c": paired(reply("wrong"), reply("right"))}
        known = {("a", True, "right"): True, ("b", True, "right"): True,
                 ("c", True, "wrong"): False}
        self.assertEqual(set(review_set(rows, known)), {"c"})
        known["c", True, "right"] = True
        counts = score_answers(rows, {}, known)["open"]
        self.assertEqual((counts["gains"], counts["losses"]), (1, 1))
        self.assertEqual((counts["changed_ids"], counts["changed_final"]), (2, 1))

    def test_held_wordings_share_an_item(self):
        rows = {"F1a": paired(reply("x"), reply("y"), "confirm"),
                "F1b": paired(reply("y"), reply("x"), "confirm")}
        known = {(k, True, text): text == "x" for k in rows for text in ("x", "y")}
        result = score_answers(rows, {}, known)["confirm"]
        self.assertEqual((result["items"], result["gains"], result["losses"]), (1, 1, 1))
        self.assertEqual(result["paired_p"], 1.0)


if __name__ == "__main__":
    unittest.main()
# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.45.21.8
