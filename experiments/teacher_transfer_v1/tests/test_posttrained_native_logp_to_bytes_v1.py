#!/usr/bin/env python3
"""Full-native-logp projection math and binary-fidelity tests, no model needed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import posttrained_native_logp_to_bytes_v1 as module
import instruction_posttrained_firstbyte_kd_v1 as byte
import instruction_posttrained_tokenizer_audit_v1 as pins

class ExactProjection(unittest.TestCase):
    def test_full_distribution_not_source_topk(self):
        mapping=np.array([97,97,98,256,257],dtype=np.uint16)
        logits=np.array([1.2,0.1,0.5,-0.3,-7.],dtype=np.float64)
        probs=np.exp(logits-np.log(np.exp(logits).sum()))
        q,mass=module.project_full_logp(np.log(probs).astype(np.float32),mapping)
        self.assertAlmostEqual(mass,1.0,places=6)
        self.assertAlmostEqual(q[97],probs[0]+probs[1],places=6)
        self.assertAlmostEqual(q[98],probs[2],places=6)
        self.assertAlmostEqual(q[256],probs[3],places=6)
        self.assertAlmostEqual(q[257],probs[4],places=6)
        self.assertAlmostEqual(sum(q),1,places=10)
        self.assertNotAlmostEqual(q[97],probs[0],places=3)

    def test_rejects_topk_renorm_and_nonfinite(self):
        ids=np.array([65,66,67,byte.UNRESOLVED],dtype=np.uint16)
        bads=[np.log(np.array([0.1,0.2,0.3,0.2])),
              np.array([0,-1,-2,float("nan")]),
              np.array([0,-1,-2,float("inf")]),
              np.array([0.2,-2,-3,-4]),
              np.zeros(4),
              np.zeros(3)]
        for x in bads:
            with self.subTest(x=x):
                with self.assertRaises(ValueError):
                    module.project_full_logp(x,ids)

    def test_output_fp32_roundtrip_tolerance(self):
        rng=np.random.default_rng(20261101)
        widths=10000
        ids=rng.integers(0,byte.TOTAL_EVENTS,size=widths,dtype=np.uint16)
        logits=rng.normal(size=widths)
        logp=(logits-np.log(np.exp(logits-logits.max()).sum())-logits.max()).astype("<f4")
        out,mass=module.project_full_logp(logp,ids)
        r=np.frombuffer(out.astype("<f4").tobytes(),dtype="<f4")
        self.assertLess(abs(r.sum(dtype=np.float64)-1),1e-6)
        self.assertLess(abs(mass-1),1e-6)

    def test_full_file_native_header_and_width(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"real-looking-fake-logp.bin"
            width=pins.PINS["lfm-post"]["output_width"]
            l=-np.log(width)
            arr=np.full(width,l,dtype="<f4")
            path.write_bytes(module.LP_MAGIC+struct.pack("<IQ",width,1)+arr.tobytes())
            mm=module.check_logp_file(path,"lfm-post",1)
            self.assertEqual(mm.shape,(1,width))
            self.assertEqual(mm[0,0],np.float32(l))
            with self.assertRaises(ValueError):
                module.check_logp_file(path,"nemotron-post",1)
            with self.assertRaises(ValueError):
                module.check_logp_file(path,"lfm-post",2)
            with self.assertRaises(ValueError):
                module.check_logp_file(path,"lfm-post",0)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                module.check_logp_file(path,"lfm-post",1)

    def test_good_bad_scorer_nll_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"rows.jsonl"
            reqs=[("one",[1,2],[(0,35,2,9)])]
            good=[{"window_id":"one","token_index":35,"gold_teacher_id":2,
                   "gold_nll_nats":2.3}]
            p.write_text(json.dumps(good[0])+"\n")
            self.assertEqual(module.read_optional_nll_receipt(
                p,reqs,[{"teacher_gold_nll":2.3}]),module.sha(p))
            good[0]["gold_teacher_id"]=3
            p.write_text(json.dumps(good[0])+"\n")
            with self.assertRaises(ValueError):
                module.read_optional_nll_receipt(p,reqs,[{"teacher_gold_nll":2.3}])

class PinnedMaps(unittest.TestCase):
    def test_native_event_map_pins_and_eot(self):
        root=os.getenv("T64_INSTRUCTION_ROOT")
        if not root:self.skipTest("private model metadata absent")
        for slug in pins.PINS:
            with self.subTest(teacher=slug):
                file=Path(root)/"firstbyte-001"/(slug+"-byte-events.u16")
                ids=module.check_source_event_map(file,slug)
                self.assertEqual(ids.shape,(pins.PINS[slug]["output_width"],))
                self.assertEqual(int(ids[pins.PINS[slug]["eos_id"]]),byte.CHAT_EOT)
                with tempfile.TemporaryDirectory() as td:
                    new=Path(td)/"altered.u16"
                    new.write_bytes(file.read_bytes()+b"\0")
                    with self.assertRaises(ValueError):
                        module.check_source_event_map(new,slug)

    def test_mixed_logit_rows_not_valid_model_output_claim(self):
        root=os.getenv("T64_INSTRUCTION_ROOT")
        if not root:self.skipTest("private C1 scorer metadata absent")
        r=Path(root)
        source=r/"c1-native-nemotron-001"
        meta=json.loads((source/"MANIFEST.json").read_text())
        self.assertTrue(meta["terminal_teacher_EOT_not_ULTRA_EOS"]
                        if "terminal_teacher_EOT_not_ULTRA_EOS" in meta else
                        meta["student_terminal_not_valid_kd"])
        self.assertFalse(meta["real_native_teacher_logits_measured"])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                module.run(source,r,"nemotron-post",Path(td)/"absent.logp",
                           Path(td)/"new")
            self.assertFalse((Path(td)/"new").exists())

if __name__=="__main__":
    unittest.main()
