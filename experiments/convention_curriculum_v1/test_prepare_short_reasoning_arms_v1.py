#!/usr/bin/env python3
"""No-inference regression tests for the proposed Ultra scratchpad data pipeline."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers
import prepare_short_reasoning_arms_v1 as prep
import verify_short_reasoning_arms_v1 as verify


class ShortReasoningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "Reason": 1,
                                                "Answer": 2, ".": 3}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = self.base / "tokenizer.json"
        tokenizer.save(str(self.tokenizer))
        self.tok_sha = prep.digest(self.tokenizer.read_bytes())
        self.source = {
            "source_id": "source-one", "source_group": "family-one",
            "fact_cluster": "fact-one", "topic": "retro_games_hardware",
            "role": "train", "approved_for_training": True, "fixture_only": False,
            "text": "A Nintendo 64 controller has a Control Stick and three prongs."
        }
        self.source["source_sha256"] = prep.digest(self.source["text"].encode())
        self.candidate = {
            "candidate_id": "candidate-one", "candidate_sha256": "sha-immutable",
            "source_ids": ["source-one"], "source_shas": {
                "source-one": self.source["source_sha256"]},
            "source_group": "family-one", "fact_cluster": "fact-one",
            "role": "train", "fixture_only": False, "source_approved_for_training": True,
            "topic": "retro_games_hardware", "record_type": "qa",
            "messages": [
                {"role": "user", "content": "Describe the original controller."},
                {"role": "assistant", "content": "It has a Control Stick and three prongs."}
            ],
            "evidence": [{"source_id": "source-one",
                          "quote": "Control Stick and three prongs",
                          "target_span": "Control Stick and three prongs"}]
        }
        import forge
        self.candidate = forge.seal({k:v for k,v in self.candidate.items() if k != "candidate_sha256"}, "candidate_sha256")
        self.review = {"review_status": "UNCLEAN_AWAIT_INDEPENDENT_REVIEW",
                       "candidate": self.candidate}
        self.explanations = {
            "candidate-one": (
                "A stick.",
                "A Control Stick and three prongs.",
                "The controller has a Control Stick and three prongs, features named by the reviewed source."
            )
        }

    def fixture(self):
        with patch.object(prep, "RATIONALES", self.explanations), \
             patch.object(prep, "TOKENIZER_SHA", self.tok_sha):
            return prep.build([self.review], [self.source], self.tokenizer, self.tok_sha)

    def test_frozen_source_and_candidate_pairing(self):
        rows, report = self.fixture()
        self.assertTrue(report["paired_complete"], report["errors"])
        self.assertEqual([len(rows[x]) for x in prep.ROLES], [1, 1, 1, 1])
        outputs = [rows[x][0]["final_answer"] for x in prep.ROLES]
        self.assertEqual(len(set(outputs)), 1)
        self.assertEqual({rows[x][0]["final_answer_sha256"] for x in prep.ROLES},
                         {prep.digest(outputs[0].encode())})
        self.assertFalse(rows["direct"][0]["teacher_scoring_candidate"])

    def test_reject_wrong_tokenizer(self):
        with patch.object(prep, "RATIONALES", self.explanations):
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                prep.build([self.review], [self.source], self.tokenizer, self.tok_sha)

    def test_reject_evaluation_role(self):
        candidate = copy.deepcopy(self.review)
        candidate["candidate"]["role"] = "confirmation"
        import forge
        c = candidate["candidate"]
        candidate["candidate"] = forge.seal({k:v for k,v in c.items() if k != "candidate_sha256"}, "candidate_sha256")
        with patch.object(prep, "RATIONALES", self.explanations), \
             patch.object(prep, "TOKENIZER_SHA", self.tok_sha):
            with self.assertRaisesRegex(ValueError, "non-training"):
                prep.build([candidate], [self.source], self.tokenizer, self.tok_sha)

    def test_reject_source_sha_tamper(self):
        source = dict(self.source, text="An altered source without its matching hash.")
        with patch.object(prep, "RATIONALES", self.explanations), \
             patch.object(prep, "TOKENIZER_SHA", self.tok_sha):
            with self.assertRaisesRegex(ValueError, "source digest"):
                prep.build([self.review], [source], self.tokenizer, self.tok_sha)

    def test_output_never_overwrites(self):
        rows, report = self.fixture()
        folder = self.base / "experiment"
        prep.write(rows,report,folder)
        with self.assertRaises(FileExistsError):
            prep.write(rows,report,folder)

    def test_independent_verifier_detects_tampered_answer(self):
        rows, report = self.fixture()
        folder = self.base / "experiment"
        prep.write(rows, report, folder)
        with patch.object(verify, "EXPECTED_TOKENIZER_SHA", self.tok_sha):
            result = verify.check(folder, self.tokenizer)
        self.assertTrue(result["passed"])
        path = folder / "reason_16.jsonl"
        data = [json.loads(x) for x in path.read_text().splitlines()]
        data[0]["messages"][-1]["content"] = "changed output"
        path.write_text(json.dumps(data[0])+"\n")
        with patch.object(verify, "EXPECTED_TOKENIZER_SHA", self.tok_sha):
            with self.assertRaisesRegex(ValueError, "output file changed"):
                verify.check(folder, self.tokenizer)

    def test_source_role_collision(self):
        colliding = dict(self.source, role="selection")
        with patch.object(prep, "RATIONALES", self.explanations), \
             patch.object(prep, "TOKENIZER_SHA", self.tok_sha):
            with self.assertRaisesRegex(ValueError, "source not train approved"):
                prep.build([self.review], [colliding], self.tokenizer, self.tok_sha)

    def test_no_partial_reasoning_sentence_when_cap_too_short(self):
        tok = Tokenizer.from_file(str(self.tokenizer))
        option = prep.select_reasoning(tok, ("unreasonably verbose " * 25,), 4)
        self.assertIsNone(option)


if __name__ == "__main__":
    unittest.main()
