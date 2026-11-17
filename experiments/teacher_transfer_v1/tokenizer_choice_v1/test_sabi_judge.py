#!/usr/bin/env python3
import json, tempfile, unittest
from pathlib import Path
from experiments.teacher_transfer_v1.tokenizer_choice_v1.sabi_judge import build_messages, parse_rating, judge


class TestSabiJudge(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_rating("thinking...\nRATING: 2"), 2)
        self.assertIsNone(parse_rating("RATING: 5"))
        self.assertIsNone(parse_rating(""))

    def test_blind(self):
        row = {"blind_id": "blind_0001", "prompt": "Q?", "source_passage": "P", "answer": "A", "teacher_id": "x"}
        text = json.dumps(build_messages(row))
        self.assertNotIn("teacher", text)
        self.assertNotIn("blind_0001", text)

    def test_resume(self):
        rows = [{"blind_id": f"b{i}", "prompt": "Q", "answer": "A"} for i in range(3)]
        calls = []
        chat = lambda m: calls.append(1) or "RATING: 1"
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.jsonl"
            self.assertEqual(judge(rows[:2], out, chat)["judged"], 2)
            r = judge(rows, out, chat)
            self.assertEqual((r["judged"], r["already_done"]), (1, 2))
            self.assertEqual(len(out.read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
