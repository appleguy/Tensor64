#!/usr/bin/env python3
"""Synthetic CPU-negative tests for the real-complete-head independent oracles."""
from __future__ import annotations
import json
import math
import struct
import unittest

from gpu1_mellum_fullhead_v1 import numerical_audit, WIDTH, EOS
from audit_real_mellum_head_v1 import oracle

class NativeCompleteHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logp=-math.log(WIDTH)
        cls.rows=[{"id":i,"logprob":cls.logp} for i in range(WIDTH)]
    def test_full_98304_exact_mass_and_EOS(self):
        r,_=numerical_audit(self.rows)
        self.assertEqual(r["token_class_records"],WIDTH)
        self.assertTrue(r["ids_cover_all_0_to_98303"])
        self.assertTrue(r["full_mass_proven"])
        self.assertAlmostEqual(r["observed_mass_without_residual_normalization"],1.0,places=8)
        self.assertAlmostEqual(r["eos28_probability_unadjusted"],1/WIDTH,places=9)
    def test_truncation_not_mislabeled_as_full_distribution(self):
        r,_=numerical_audit(self.rows[:-1])
        self.assertFalse(r["ids_cover_all_0_to_98303"])
        self.assertFalse(r["full_mass_proven"])
        self.assertGreater(r["explicit_unreturned_probability_residual_estimate"],0)
    def test_duplicate_class_never_allowed(self):
        with self.assertRaisesRegex(RuntimeError,"Duplicate"):
            numerical_audit([self.rows[0],self.rows[0]])
    def test_positive_logprob_invalid(self):
        with self.assertRaisesRegex(RuntimeError,"Positive"):
            numerical_audit([{"id":EOS,"logprob":0.1}])
    def test_independent_structural_residual_and_binary_id_identity(self):
        arr={"completion_probabilities":[{"top_logprobs":self.rows}]}
        raw=json.dumps(arr)
        binary=struct.pack("<"+str(WIDTH)+"f",*([self.logp]*WIDTH))
        mapping=[16384]*WIDTH
        mapping[0]=2
        mapping[EOS]=16384
        doc=oracle(raw,binary,mapping)
        self.assertAlmostEqual(doc["source_mass_original_no_renorm"],1.0,places=8)
        self.assertAlmostEqual(doc["projected_firsthop_residual_mass_no_renorm"],(WIDTH-1)/WIDTH,places=6)
        self.assertTrue(doc["native_EOS28_firsthop_to_residual"])
        self.assertEqual(doc["student_eos0_mass"],0)
        self.assertEqual(doc["student_pad1_mass"],0)
    def test_oracle_rejects_malformed_float32_length(self):
        raw=json.dumps({"completion_probabilities":[{"top_logprobs":self.rows}]})
        with self.assertRaisesRegex(ValueError,"width mismatch"):
            oracle(raw,b"\x00\x00\x00\x00",[16384]*WIDTH)

if __name__=="__main__":unittest.main()
