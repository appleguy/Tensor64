#!/usr/bin/env python3
"""Synthetic negative/control checks for off-console Mellum native-byte/EOT.

No real teacher source/corpus is loaded by these tests. The exact private
teacher original tokenizer/hash is verified separately during actual work.
"""
from __future__ import annotations
import math
import unittest
from mellum_native_nextbyte_eot_v1 import (
    byte_inverse,extract_native_first_bytes,WIDTH,EOS)

class MellumNativeEOTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inv=byte_inverse()
        reverse={b:c for c,b in inv.items()}
        vocab={}
        for i in range(WIDTH):
            glyph=reverse[i&255]+reverse[(i>>8)&255]
            if i>=65536:glyph+=reverse[(i>>16)&255]
            vocab[glyph]=i
        assert len(vocab)==WIDTH
        cls.normal={"model":{"type":"BPE","vocab":vocab},
            "added_tokens":[
                {"id":0,"content":"<|bos|>","special":True},
                {"id":EOS,"content":"<|im_end|>","special":True},
                {"id":123,"content":"<|thinking|>","special":True}]}
    def test_raw_byte_inverse_covers_every_byte(self):
        x=byte_inverse()
        self.assertEqual(len(x),256)
        self.assertEqual(set(x.values()),set(range(256)))
    def test_eot_is_separate_not_first_byte(self):
        first,controls,invalid=extract_native_first_bytes(self.normal)
        self.assertEqual(len(first),WIDTH)
        self.assertEqual(first[EOS],256)
        self.assertEqual(first[0],257)
        self.assertEqual(first[123],257)
        self.assertEqual(invalid,0)
        self.assertEqual(controls,{0,EOS,123})
        self.assertEqual(set(first[:512]),set(range(258)))
    def test_invalid_non_bytelevel_ordinary_is_explicit_residual(self):
        doc={"model":{"type":"BPE","vocab":dict(self.normal["model"]["vocab"])},
             "added_tokens":self.normal["added_tokens"]}
        glyph=next(k for k,v in doc["model"]["vocab"].items() if v==126)
        del doc["model"]["vocab"][glyph]
        doc["model"]["vocab"]["🐍"]=126
        first,_,invalid=extract_native_first_bytes(doc)
        self.assertEqual(invalid,1)
        self.assertEqual(first[126],257)
    def test_missing_id_rejected(self):
        doc={"model":{"type":"BPE",
              "vocab":dict(self.normal["model"]["vocab"])},
             "added_tokens":self.normal["added_tokens"]}
        doc["model"]["vocab"].pop(next(iter(doc["model"]["vocab"])))
        with self.assertRaises(ValueError):
            extract_native_first_bytes(doc)
    def test_wrong_original_vocab_type_rejected(self):
        doc={"model":{"type":"Unigram",
             "vocab":dict(self.normal["model"]["vocab"])},
             "added_tokens":self.normal["added_tokens"]}
        with self.assertRaises(ValueError):
            extract_native_first_bytes(doc)

if __name__=="__main__":
    unittest.main()
