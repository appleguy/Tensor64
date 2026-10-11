#!/usr/bin/env python3
"""Fixture tests for validate_ultra_data.py."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_ultra_data import Checker  # noqa: E402

TOPICS = [
    {"topic_id": "T0001", "domain": "n64_games", "title": "Majora's Mask", "split": "eval"},
    {"topic_id": "T0002", "domain": "n64_games", "title": "Mario Kart 64", "split": "train"},
    {"topic_id": "T0003", "domain": "ultra_self", "title": "Who is Ultra", "split": "shared"},
]
SINGLE = {"id": "ES0001", "topic_id": "T0001", "domain": "n64_games", "category": "knowledge",
          "prompt": "What do I need to play Majora's Mask?", "length_class": "short",
          "gold_answer": "You need the Expansion Pak! It bumps me from 4 MB to 8 MB of memory.",
          "must_include": [["Expansion Pak"], ["8 MB", "eight megabytes"]], "must_not_include": [], "notes": ""}
MC = {"id": "MC0001", "topic_id": "T0001", "domain": "n64_games", "question": "Which accessory does Majora's Mask need?",
      "choices": ["Expansion Pak", "Rumble Pak", "Transfer Pak", "Controller Pak"], "answer_index": 0}
SESSION = {"id": "S0001", "topic_ids": ["T0003"], "domain": "smalltalk_play", "turns": [
    {"role": "user", "content": "Hi, I'm Priya!"}, {"role": "assistant", "content": "Hi Priya! I'm Ultra."},
    {"role": "user", "content": "What's my name?"}, {"role": "assistant", "content": "You're Priya, of course!"}],
    "probes": [{"turn": 3, "must_include": [["Priya"]], "check": "recalls name"}]}
TRAIN = {"id": "D0001", "topic_ids": ["T0002"], "domain": "n64_games", "turns": [
    {"role": "user", "content": "Any tips for Rainbow Road in Mario Kart 64?"},
    {"role": "assistant", "content": "Hug the inside rail and save your mushrooms for the long straights. Rad track!"}]}


def write(root: Path, single=SINGLE, train=TRAIN) -> None:
    (root / "eval").mkdir()
    (root / "train").mkdir()
    (root / "topics.jsonl").write_text("\n".join(json.dumps(t) for t in TOPICS))
    (root / "eval/ultra_eval_single.jsonl").write_text(json.dumps(single))
    (root / "eval/ultra_eval_mc.jsonl").write_text(json.dumps(MC))
    (root / "eval/ultra_eval_sessions.jsonl").write_text(json.dumps(SESSION))
    (root / "train/ultra_sft_shard_00.jsonl").write_text(json.dumps(train))


def run(**kw) -> Checker:
    with tempfile.TemporaryDirectory() as d:
        write(Path(d), **kw)
        c = Checker(Path(d))
        c.run()
        return c


class TestValidator(unittest.TestCase):
    def test_clean_fixture_passes(self):
        self.assertEqual(run().errors, [])

    def test_partial_shard_passes_basic_but_fails_eval_readiness(self):
        basic = run()
        self.assertEqual(basic.errors, [])
        basic.eval_ready()
        joined = " | ".join(basic.errors)
        self.assertIn("eval_readiness", joined)
        self.assertIn("eval_sessions", joined)
        self.assertIn("JUDGE_RUBRIC.md", joined)

    def test_violations_are_caught(self):
        bad_train = dict(TRAIN, topic_ids=["T0001"], turns=[TRAIN["turns"][0], {
            "role": "assistant", "content": "As an AI, I think **Rainbow Road** is fun. My Wii is better."}])
        msgs = " | ".join(run(train=bad_train).errors)
        for needle in ("split eval", "banned assistant phrase", "markdown", "post-2002 term"):
            self.assertIn(needle, msgs)

    def test_gold_must_satisfy_rubric_and_no_leak(self):
        bad_single = dict(SINGLE, must_include=[["Transfer Pak"]])
        leak = dict(TRAIN, turns=[TRAIN["turns"][0], {"role": "assistant",
                    "content": "You need the Expansion Pak! It bumps me from 4 MB to 8 MB of memory."}])
        msgs = " | ".join(run(single=bad_single, train=leak).errors)
        self.assertIn("fails its own must_include", msgs)
        self.assertIn("shares 8-gram with eval", msgs)


if __name__ == "__main__":
    unittest.main()
