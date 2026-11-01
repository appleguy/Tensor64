#!/usr/bin/env python3
"""Pinned C1 post-trained/Base tokenizer diagnostic receipt and failure fixtures."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import audit_lfm_posttrained_base_tokenization_equivalence_v1 as a

class PinnedPosttrainedTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=os.environ.get("T64_INSTRUCTION_ROOT")
        c1=os.environ.get("T64_C1_SOURCE")
        if not raw or not c1:
            raise unittest.SkipTest("private source roots not supplied")
        cls.root=Path(raw)
        cls.c1=Path(c1)
        cls.base=cls.root/"lfm-base-historical/tokenizer.json"
        cls.post=cls.root/"lfm-post/tokenizer.json"
        cls.receipt=cls.root/"LFM_POSTTRAINED_BASE_TOKENIZATION_EQUIVALENCE_20261101.json"

    def test_official_base_and_post_sha_stay_distinct(self):
        self.assertEqual(a.digest(self.base),a.BASE_SHA)
        self.assertEqual(a.digest(self.post),a.POST_SHA)
        self.assertNotEqual(a.BASE_SHA,a.POST_SHA)
        self.assertEqual(a.digest(self.c1/"ULTRA16K_TRAIN_EXPORT_v1.json"),a.C1_SHA)

    def test_actual_receipt_counts_and_source_limits(self):
        r=json.loads(self.receipt.read_text())
        self.assertEqual(r["schema"],a.SCHEMA)
        self.assertEqual(r["C1_records"],21)
        self.assertEqual(r["C1_visible_messages_compared"],51)
        self.assertEqual(r["synthetic_trial_count"],20000)
        self.assertEqual(r["synthetic_seed"],20261101)
        self.assertEqual(r["C1_token_id_mismatches"],0)
        self.assertEqual(r["synthetic_token_id_mismatches"],0)
        self.assertTrue(r["pretokenizer_regex_structurally_differs"])
        self.assertFalse(r["teacher_weights_loaded"])
        self.assertFalse(r["gpu_used"])

    def test_output_create_only(self):
        with self.assertRaises(FileExistsError):
            a.run(self.base,self.post,self.c1,self.receipt)

    def test_modified_posttrained_tokenizer_refused_before_output(self):
        with tempfile.TemporaryDirectory() as td:
            wrong=Path(td)/"tokenizer.json"
            wrong.write_bytes(self.post.read_bytes()+b"\n")
            dest=Path(td)/"AUDIT.json"
            with self.assertRaises(ValueError):
                a.run(self.base,wrong,self.c1,dest)
            self.assertFalse(dest.exists())

if __name__=="__main__":
    unittest.main()
