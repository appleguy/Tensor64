#!/usr/bin/env python3
"""CPU-only malformed-input/replay guards for real LFM→Ultra BPM aggregators."""
from __future__ import annotations
import gc
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_native_ultra_bpm_c1_v1 as m
import measure_ultra_bpm_gold_alignment_c1_v1 as g


class FullDistributionSafety(unittest.TestCase):
    def test_full_native_softmax_and_reject_corruption(self):
        native, mass=m.distribution(np.log(np.array([.2,.3,.5])))
        self.assertAlmostEqual(mass,1)
        np.testing.assert_allclose(native,[.2,.3,.5],atol=1e-12)
        for bad in (np.array([-1.0,-1.0,-1.0]),
                    np.array([float("nan"),-.3,-.7]),
                    np.array([0.1,-.2,-.3])):
            with self.assertRaises(ValueError):
                m.distribution(bad)

    def test_real_logp_file_requires_exact_header_and_size(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"s.bin"
            raw=np.log(np.ones((2,4),np.float32)/4)
            good=b"T64LP001"+struct.pack("<IQ",4,2)+raw.astype("<f4").tobytes()
            path.write_bytes(good)
            with mock.patch.object(m,"SOURCE_WIDTH",4), mock.patch.object(m,"ROWS",2):
                array=m.logp_matrix(path)
                self.assertEqual(array.shape,(2,4))
                self.assertTrue(np.isfinite(array).all())
                # Windows denies writes while np.memmap owns the open handle.
                del array
                gc.collect()
                path.write_bytes(good+b"extra")
                with self.assertRaises(ValueError):m.logp_matrix(path)
                path.write_bytes(b"BADMAGIC"+good[8:])
                with self.assertRaises(ValueError):m.logp_matrix(path)

    def test_quantiles_and_topk(self):
        data=np.array([1,2,3,4],np.float64)
        self.assertEqual(m.quantiles(data)["count"],4)
        self.assertAlmostEqual(m.top_mass(data,2),7)
        with self.assertRaises(ValueError):
            m.quantiles([])


class C1BinaryGoldReplaySafety(unittest.TestCase):
    @staticmethod
    def make_fixture(root):
        req=bytearray(b"T64RQ002"+struct.pack("<II",2,26))
        docs=[]
        for i in range(26):
            name=f"unit_context_{i:02d}"
            enc=name.encode("ascii")
            row={"teacher_logits_index":1,"student_position":i,
                 "source_native_gold_id":42,"student_native_gold_id":100}
            req.extend(struct.pack("<III",len(enc),2,1))
            req.extend(enc)
            req.extend(struct.pack("<ii",7,11))
            req.extend(struct.pack("<IIiI",1,i,42,100))
            docs.append({"sample_id":name,"row_receipts":[row]})
        request=root/"requests.bin"
        rows=root/"rows.jsonl"
        manifest=root/"MANIFEST.json"
        request.write_bytes(req)
        rows.write_text("".join(json.dumps(x)+"\n" for x in docs))
        meta={
            "production_training_authorized":False,
            "student_tokenizer_sha256":"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98",
            "row_index_sha256":m.filehash(rows),
            "teacher_scoring_request_sha256":m.filehash(request)}
        manifest.write_text(json.dumps(meta))
        return manifest,rows,request

    def test_validate_binary_positions_and_gold_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            manifest,rows,requests=self.make_fixture(root)
            with mock.patch.object(g,"ROWS",26):
                flattened,meta_hash,bin_hash=g.validated_rows(manifest,rows,requests)
            self.assertEqual(len(flattened),26)
            self.assertEqual(meta_hash,m.filehash(rows))
            self.assertEqual(bin_hash,m.filehash(requests))
            # Alter a native gold ID and re-hash the now-corrupt request:
            # strict matching against independent row receipts must still fail.
            data=bytearray(requests.read_bytes())
            data[-4:]=struct.pack("<I",101)
            requests.write_bytes(data)
            man=json.loads(manifest.read_text())
            man["teacher_scoring_request_sha256"]=m.filehash(requests)
            manifest.write_text(json.dumps(man))
            with mock.patch.object(g,"ROWS",26):
                with self.assertRaisesRegex(ValueError,"gold token/position"):
                    g.validated_rows(manifest,rows,requests)

    def test_probabilities_and_gold_rank_retain_native_full_tail(self):
        logits=np.full((1,128000),np.log(1e-9),np.float64)
        probs=np.full(128000,1e-9)
        probs[42]=0.60
        probs[7]=0.399872001  # Sum is exactly 1, without absent tail.
        probs/=probs.sum()
        logits[:]=np.log(probs)
        mapping=np.zeros(128000,dtype=np.int32)
        mapping[42]=100
        mapping[7]=101
        rec=g.summarize_selected(logits,[(0,{"source_native_gold_id":42,
                                               "student_native_gold_id":100})],mapping)
        self.assertEqual(rec["n"],1)
        self.assertEqual(rec["source_gold_maps_to_exact_Ultra_gold_ID"]["count"],1)
        self.assertEqual(rec["BPM_Ultra_gold_rank_le_32"]["count"],1)
        self.assertEqual(rec["BPM_Ultra_gold_probability_exact_zero"]["count"],0)


if __name__=="__main__":
    unittest.main()
