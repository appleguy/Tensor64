#!/usr/bin/env python3
"""Independent ABI, source-hash, corruption and scientific-boundary checks."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import posttrained_c1_scoring_requests_v1 as c1
import instruction_posttrained_tokenizer_audit_v1 as identity

class ContractUnits(unittest.TestCase):
    def test_request_roundtrip_and_truncated_corruption(self):
        r=[("sample-1",[3,5,8],[(0,0,5,1),(1,2,8,0)])]
        raw=c1.encode_requests(r)
        self.assertEqual(c1.readback_requests(raw),r)
        with self.assertRaises(ValueError):
            c1.readback_requests(raw[:-1])
        with self.assertRaises(ValueError):
            c1.readback_requests(raw+b"garbage")
        with self.assertRaises(ValueError):
            c1.readback_requests(b"NOPE"+raw[4:])
        bad=bytearray(raw);bad[8]=0
        with self.assertRaises(ValueError):c1.readback_requests(bytes(bad))

    def test_request_invalid_out_of_order_gold(self):
        bad=[("x",[1,2,3],[(2,0,1,0),(1,1,2,0)])]
        with self.assertRaises(ValueError):
            c1.readback_requests(c1.encode_requests(bad))
        bad=[("x",[1,2,3],[(0,1,-1,2)])]
        with self.assertRaises(ValueError):
            c1.readback_requests(c1.encode_requests(bad))

    def test_exact_raw_utf8_byte_boundaries(self):
        data="こんにちは世界".encode("utf-8")
        parts=[data[:1],data[1:3],data[3:6],data[6:]]
        self.assertEqual(c1.byte_starts(parts,data)[-1][1],len(data))
        self.assertFalse(c1.valid_utf8_prefix(data[:1]))
        self.assertFalse(c1.valid_utf8_prefix(data[:2]))
        self.assertTrue(c1.valid_utf8_prefix(data[:3]))
        with self.assertRaises(ValueError):
            c1.byte_starts(parts,data+b"!")

    def test_native_added_token_in_answer_rejected(self):
        tok={"model":{"vocab":{"a":0}},"added_tokens":[{"content":"<|im_end|>","id":1}]}
        self.assertEqual(c1.source_token_bytes(tok,[0]),[b"a"])
        with self.assertRaises(ValueError):
            c1.source_token_bytes(tok,[1])

    def test_no_overwrite_of_verified_private_output(self):
        with self.assertRaises(FileExistsError):
            c1.build(Path("/never"),Path("/never"),"nemotron-post",Path(__file__).parent)

class RealC1Readback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a=os.getenv("T64_INSTRUCTION_ROOT")
        b=os.getenv("T64_C1_SOURCE")
        if not (a and b):
            raise unittest.SkipTest("private native scorer input root needed")
        cls.root=Path(a);cls.source=Path(b)
        cls.roles,cls.rows,cls.spans,cls.ids,cls.flags=c1.checked_input(cls.source)
        cls.row_by_id={x["record_id"]:x for x in cls.rows}

    def test_all_record_lineage_and_unapproved_training_boundary(self):
        self.assertEqual(self.roles["records"],21)
        self.assertEqual(self.roles["assistant_target_positions"],733)
        self.assertEqual(set(x["role"] for x in self.rows),{"train"})
        self.assertTrue(all(x["accepted_for_teacher_scoring"] and
                            not x["accepted_for_training"] and
                            not x["source_global_disjointness_certified"]
                            for x in self.rows))

    def test_native_teacher_forcing_replay_and_mask(self):
        for kind,expected_valid in [("nemotron-post",632),("lfm-post",639)]:
            with self.subTest(teacher=kind):
                path=self.root/("c1-native-"+kind.split("-")[0]+"-001")
                raw=(path/"requests.bin").read_bytes()
                mf=json.loads((path/"MANIFEST.json").read_text())
                idx=c1.jsonl(path/"row_index.jsonl")
                self.assertEqual(c1.sha_bytes(raw),mf["teacher_scoring_request_sha256"])
                self.assertEqual(mf["C1_input_manifest_sha256"],c1.EXPECTED_C1_SHA)
                self.assertFalse(mf["real_native_teacher_logits_measured"])
                self.assertFalse(mf["production_training_authorized"])
                self.assertEqual(mf["counts"]["actual_byte_targets"],expected_valid)
                self.assertEqual(mf["counts"]["terminal_diagnostics"],21)
                self.assertEqual(mf["counts"]["student_supervised_positions"],733)
                self.assertEqual(len(idx),26)
                reqs=c1.readback_requests(raw)
                self.assertEqual(len(reqs),26)
                self.assertEqual(sum(len(x[2]) for x in reqs),expected_valid+21)
                for (name,prompt,triples),receipt in zip(reqs,idx):
                    self.assertEqual(name,receipt["sample_id"])
                    self.assertEqual(receipt["record_lineage_sha256"],
                                     self.row_by_id[receipt["record_id"]]["lineage_sha256"])
                    self.assertEqual(len(triples),len(receipt["row_receipts"]))
                    for (p,st,gold,student),src in zip(triples,receipt["row_receipts"]):
                        self.assertEqual((p,st,gold,student),
                             (src["teacher_logits_index"],src["student_position"],
                              src["source_native_gold_id"],src["student_native_gold_id"]))
                        self.assertEqual(int(self.ids[st]),student)
                        self.assertEqual(int(self.flags[st]),1)
                        self.assertNotEqual(student,1)
                        if src["scoring_eligible"]:
                            self.assertEqual(gold,prompt[p+1])
                            self.assertNotEqual(student,0)
                            self.assertTrue(src["source_visible_byte_prefix_verified"])
                        else:
                            self.assertEqual(student,0)
                            self.assertEqual(src["loss_family"],
                                             "terminal_diagnostic_ONLY_not_KD")
                            self.assertEqual(p,len(prompt)-1)

    def test_exact_source_native_answer_replay(self):
        for kind in identity.PINS:
            with self.subTest(teacher=kind):
                reqs,meta,count=c1.compile_model(self.source,self.root,kind)
                self.assertEqual(count["source_records"],21)
                self.assertEqual(count["teacher_assistant_turns"],26)
                self.assertEqual(len(reqs),26)
                self.assertEqual(count["student_suffix_newline_or_crossing"],26)
                # This is a NEW in-memory recompile with full official
                # chat template + independently verified student serialization.
                expected=self.root/("c1-native-"+kind.split("-")[0]+"-001")
                self.assertEqual(c1.encode_requests(reqs),(expected/"requests.bin").read_bytes())
                self.assertEqual(b"".join(c1.json_line(x) for x in meta),
                                 (expected/"row_index.jsonl").read_bytes())
                self.assertEqual(count["student_answer_plus_newline_tokens"],712)
                self.assertEqual(count["actual_byte_targets"]+count["unaligned"]+
                                 count["non_utf8_byte_boundary"]+
                                 count["student_suffix_newline_or_crossing"],712)
                self.assertEqual(count["student_supervised_positions"],733)

if __name__=="__main__":
    unittest.main()
