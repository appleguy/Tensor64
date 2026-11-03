#!/usr/bin/env python3
"""Student-native first-byte mapping control and negative tests (no weights)."""
from __future__ import annotations
import unittest
from mellum_student_firstbyte_event_map_v1 import (
    mapping_for_student,byte_inverse,WIDTH,END_EVENT,OTHER_EVENT)

class StudentNativeEventMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inverse=byte_inverse()
        enc={b:c for c,b in inverse.items()}
        vocab={}
        for i in range(WIDTH):
            text=enc[i&255]+enc[(i>>8)&255]
            vocab[text]=i
        cls.vocab=vocab
        cls.doc={"model":{"type":"BPE","vocab":vocab},
                 "added_tokens":[{"id":0,"content":"<|eos|>","special":True},
                                 {"id":1,"content":"<|pad|>","special":True}]}
    def test_student_16k_eos0_pad1_and_all_256_bases(self):
        # Synthetic two-byte vocabulary lacks one-byte bases; should fail.
        with self.assertRaisesRegex(ValueError,"base bytes"):
            mapping_for_student(self.doc)
    def test_valid_256_byte_baseline_and_firstbyte_event_coverage(self):
        enc={b:c for c,b in byte_inverse().items()}
        source=dict(self.vocab)
        for i in range(2,258):
            old=enc[i&255]+enc[(i>>8)&255]
            del source[old]
            source[enc[(i-2)&255]]=i
        document={"model":{"type":"BPE","vocab":source},
            "added_tokens":self.doc["added_tokens"]}
        result,stats=mapping_for_student(document)
        self.assertEqual(result[0],END_EVENT)
        self.assertEqual(result[1],OTHER_EVENT)
        self.assertEqual(stats["ordinary_single_byte_bases"],256)
        self.assertEqual(stats["byte_bins_with_direct_student_support"],256)
        self.assertEqual(len(result),WIDTH)
    def test_missing_special_id_rejected(self):
        bad={"model":self.doc["model"],"added_tokens":[]}
        with self.assertRaisesRegex(ValueError,"EOS0/PAD1"):
            mapping_for_student(bad)
    def test_more_than_historical_two_specials_rejected(self):
        bad={"model":self.doc["model"],"added_tokens":
             self.doc["added_tokens"]+[{"id":2,"content":"<think>","special":True}]}
        with self.assertRaisesRegex(ValueError,"EOS0/PAD1"):
            mapping_for_student(bad)

if __name__=="__main__":unittest.main()
