#!/usr/bin/env python3
"""Corpus and mathematical BPE-subset contract regression, no model weights.

Small synthetic merge counterexample; original 96 diagnostic curriculum source.
"""
from __future__ import annotations
import hashlib,json,unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
PANEL=HERE/"TENSOR64_UTF8_CURRICULUM_V1.jsonl"
MANIFEST=HERE/"TENSOR64_UTF8_CURRICULUM_MANIFEST_V1.json"
SHA="a50eb914130170bc910bc90f6db9eae6def50449d37c1086bfd7557b08b595d3"
ROLE="assistant_authored_tokenizer_diagnostic_only_NOT_LM_train_or_lockbox"

class CurriculumAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=[json.loads(x) for x in PANEL.read_text(encoding="utf8").splitlines() if x.strip()]
        cls.manifest=json.loads(MANIFEST.read_text(encoding="utf8"))

    def test_exact_source_sha(self):
        self.assertEqual(hashlib.sha256(PANEL.read_bytes()).hexdigest(),SHA)
        self.assertEqual(self.manifest["file_sha256"],SHA)
    def test_exact_count_and_families(self):
        self.assertEqual(len(self.rows),96)
        self.assertEqual(len({r["id"] for r in self.rows}),96)
        self.assertEqual(len({r["family"] for r in self.rows}),12)
        self.assertEqual(set(self.manifest["per_family"].values()),{8})
    def test_role_and_reference_no_training(self):
        for row in self.rows:
            self.assertEqual(row["role"],ROLE)
            self.assertFalse(row["rights_reviewed_for_model_weight_training"])
            self.assertFalse(row["fresh_independent_lockbox"])
            text="User: "+row["prompt"]+"\nAssistant: "+row["illustrative_reference"]
            self.assertEqual(text,row["rendered_text"])
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),row["text_sha256"])
        self.assertFalse(self.manifest["training_admission"])
        self.assertFalse(self.manifest["independent_quality_lockbox"])
    def test_utf8_not_literally_ascii(self):
        count=sum(not row["rendered_text"].isascii() for row in self.rows)
        self.assertEqual(count,21)
        self.assertGreater(sum(len(x["rendered_text"].encode())-
                               len(x["rendered_text"]) for x in self.rows),0)
        sample="".join(x["rendered_text"] for x in self.rows)
        for token in ("é","μ","≥","🎮","中文"):
            self.assertIn(token,sample)

class SyntheticSubsetCounterexample(unittest.TestCase):
    @staticmethod
    def run_bpe():
        from tokenizers import Tokenizer,models
        teacher=Tokenizer(models.BPE(vocab={
            "a":0,"b":1,"c":2,"ab":3,"bc":4,"abc":5},
            merges=[("a","b"),("b","c"),("a","bc")],unk_token=None))
        student=Tokenizer(models.BPE(vocab={
            "a":0,"b":1,"c":2,"bc":3,"abc":4},
            merges=[("b","c"),("a","bc")],unk_token=None))
        return teacher,student
    def test_merge_subset_can_shorten_encoding(self):
        t,s=self.run_bpe()
        source=t.encode("abc",add_special_tokens=False).tokens
        child=s.encode("abc",add_special_tokens=False).tokens
        self.assertEqual(source,["ab","c"])
        self.assertEqual(child,["abc"])
        self.assertLess(len(child),len(source))
        self.assertTrue(set(s.get_vocab()).issubset(set(t.get_vocab())))
    def test_subset_retains_dependency_order(self):
        _,s=self.run_bpe()
        pieces=s.get_vocab()
        self.assertIn("bc",pieces)
        self.assertIn("abc",pieces)
        self.assertEqual(s.decode(s.encode("abc",add_special_tokens=False).ids),"abc")
    def test_subset_is_not_teacher_runtime_translator(self):
        # The source/student support distinct segmentation without any extra
        # student inference mapping; it is not an exact conditional KD proof.
        t,s=self.run_bpe()
        self.assertNotEqual(t.encode("abc").ids,s.encode("abc").ids)

if __name__=="__main__":unittest.main()
