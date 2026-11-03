#!/usr/bin/env python3
"""Self-contained synthetic future N64 native student-only runtime contract."""
from __future__ import annotations
import copy,unittest
import runtime_tokenizer_contract as r

def future_manifest():
    return {
        "schema":r.SCHEMA,
        "student_tokenizer_sha256":"a"*64,
        "student_vocab_id_count":16384,
        "student_embedding_row_count":16384,
        "student_output_head_row_count":16384,
        "source_utf8_roundtrip_test_passed":True,
        "components":sorted(r.COMPONENTS),
        "teacher_tokenizer_present":False,
        "teacher_vocab_runtime_bytes":0,
        "teacher_token_mapping_tables_bytes":0,
        "translator_weights_bytes":0,
        "runtime_cross_tokenizer_projection_ops":0,
        "per_token_teacher_decode_required":False,
        "host_based_translation_required":False,
        "native_student_input_encoder_built":True,
        "student_decoder_built":True,
        "N64_binary_static_dependency_reviewed":True,
        "physical_N64_verified":True,
    }
class Contract(unittest.TestCase):
    def test_synthetic_future_valid(self):
        self.assertTrue(r.validate_manifest(future_manifest()))
    def test_no_teacher_tokenizer_even_unweighted(self):
        d=future_manifest();d["teacher_tokenizer_present"]=True
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_no_runtime_projection_weights(self):
        d=future_manifest();d["translator_weights_bytes"]=128
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_no_teacher_vocab_table(self):
        d=future_manifest();d["teacher_token_mapping_tables_bytes"]=2048
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_no_bridge_even_if_zero_weights(self):
        d=future_manifest();d["runtime_cross_tokenizer_projection_ops"]=1
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_no_hidden_teacher_component(self):
        d=future_manifest();d["components"].append("teacher_tokenizer")
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_new_head_rows_must_match_student(self):
        d=future_manifest();d["student_output_head_row_count"]=131072
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_no_host_proxy_translation(self):
        d=future_manifest();d["host_based_translation_required"]=True
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_no_premature_physical_acceptance(self):
        d=future_manifest();d["physical_N64_verified"]=False
        with self.assertRaises(ValueError):r.validate_manifest(d)
    def test_no_prefix_unknown_fields(self):
        d=future_manifest();d["teacher_tokenizer_HIDDEN"]="present"
        with self.assertRaises(ValueError):r.validate_manifest(d)

if __name__=="__main__":unittest.main()
