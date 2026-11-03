#!/usr/bin/env python3
"""Fail-closed *manifest* contract: ONLY the student tokenizer on physical N64.

This is a release gate for a future N64 bundle. It is NOT a claim that an N64
binary has been inspected or that physical runtime already satisfies it.
"""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path

SCHEMA="t64-student-native-runtime-tokenizer-v1"
COMPONENTS={
    "native_student_input_encoder",
    "student_input_embeddings",
    "student_neural_core",
    "native_student_output_head",
    "student_id_to_utf8_byte_decoder",
}
REQUIRED={
    "schema","student_tokenizer_sha256","student_vocab_id_count",
    "student_embedding_row_count","student_output_head_row_count",
    "source_utf8_roundtrip_test_passed",
    "components","teacher_tokenizer_present","teacher_vocab_runtime_bytes",
    "teacher_token_mapping_tables_bytes","translator_weights_bytes",
    "runtime_cross_tokenizer_projection_ops",
    "per_token_teacher_decode_required","host_based_translation_required",
    "native_student_input_encoder_built","student_decoder_built",
    "N64_binary_static_dependency_reviewed","physical_N64_verified"
}
HEX=re.compile(r"^[0-9a-f]{64}$")
def validate_manifest(manifest:dict):
    if not isinstance(manifest,dict) or set(manifest)!=REQUIRED:
        raise ValueError("Unknown runtime bundle manifest keys/missing attributes")
    if manifest["schema"]!=SCHEMA:
        raise ValueError("Unsupported runtime tokenizer manifest schema")
    if (not isinstance(manifest["student_tokenizer_sha256"],str) or
        not HEX.fullmatch(manifest["student_tokenizer_sha256"])):
        raise ValueError("Student tokenizer source hash not bound")
    if (manifest["student_vocab_id_count"]!=16384 or
        manifest["student_embedding_row_count"]!=16384 or
        manifest["student_output_head_row_count"]!=16384):
        raise ValueError("Student embedding/output head do not match own 16K IDs")
    if set(manifest["components"])!=COMPONENTS or len(manifest["components"])!=len(COMPONENTS):
        raise ValueError("Unexpected runtime component, possible teacher/token translation")
    for name in ("teacher_vocab_runtime_bytes",
                 "teacher_token_mapping_tables_bytes",
                 "translator_weights_bytes",
                 "runtime_cross_tokenizer_projection_ops"):
        if type(manifest[name]) is not int or manifest[name]!=0:
            raise ValueError("Forbidden extra on-N64 tokenizer translation: "+name)
    for name in ("teacher_tokenizer_present","per_token_teacher_decode_required",
                 "host_based_translation_required"):
        if manifest[name] is not False:
            raise ValueError("On-N64/or external teacher translation path prohibited: "+name)
    for name in ("source_utf8_roundtrip_test_passed",
                 "native_student_input_encoder_built",
                 "student_decoder_built",
                 "N64_binary_static_dependency_reviewed",
                 "physical_N64_verified"):
        if manifest[name] is not True:
            raise ValueError("Production N64 runtime evidence missing: "+name)
    return True
def main():
    p=argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    args=p.parse_args()
    document=json.loads(args.manifest.read_text(encoding="utf8"))
    validate_manifest(document)
    print("STUDENT_ONLY_RUNTIME_MANIFEST_PASS",
          json.dumps({"schema":SCHEMA,"student_vocab":16384,
            "runtime_extra_translator_bytes":0,
            "note":"manifest only, source/binary/physical evidence must be independently audited"}))
if __name__=="__main__":main()
