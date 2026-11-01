#!/usr/bin/env python3
"""Mathematical and private pinned integration checks for byte-event KD."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import instruction_posttrained_firstbyte_kd_v1 as kd
import instruction_posttrained_tokenizer_audit_v1 as audit


class FirstByteMathematics(unittest.TestCase):
    def test_complete_partition_not_overlapping_prefix_events(self):
        labels=np.array([ord("a"),ord("a"),ord("b"),kd.CHAT_EOT,kd.UNRESOLVED],
                        dtype=np.uint16)
        logits=np.array([[0.,2.,1.,-1.,-8.],[3.,0.,0.,2.,-9.]])
        events=kd.probs_full_native(logits,labels)
        p=np.exp(logits-logits.max(1,keepdims=True))
        p=p/p.sum(1,keepdims=True)
        self.assertEqual(events.shape,(2,kd.TOTAL_EVENTS))
        np.testing.assert_allclose(events.sum(1),[1.,1.],rtol=0,atol=1e-12)
        np.testing.assert_allclose(events[:,ord("a")],p[:,0]+p[:,1],rtol=0,atol=1e-12)
        np.testing.assert_allclose(events[:,kd.CHAT_EOT],p[:,3],rtol=0,atol=1e-12)
        np.testing.assert_allclose(events[:,kd.UNRESOLVED],p[:,4],rtol=0,atol=1e-12)

    def test_rejects_malformed_logits_without_dropping_classes(self):
        ids=np.array([10,20,257],dtype=np.uint16)
        for l in [np.array([1.,2.,3.]),np.array([[1.,2.]]),
                  np.array([[1.,float("nan"),3.]]),
                  np.array([[1.,float("inf"),3.]])]:
            with self.subTest(shape=l.shape):
                with self.assertRaises(ValueError):
                    kd.probs_full_native(l,ids)

    def test_threshold_and_common_boundary_mask(self):
        q=np.zeros((3,kd.TOTAL_EVENTS))
        q[0,ord("a")]=0.999; q[0,kd.UNRESOLVED]=0.001
        q[1,ord("b")]=0.9; q[1,kd.UNRESOLVED]=0.1
        q[2,ord("c")]=1.
        student=np.array([[0.,1.,2.,-1.,-12.]]*3)
        labels=np.array([ord("a"),ord("a"),ord("b"),kd.CHAT_EOT,kd.UNRESOLVED],
                        dtype=np.uint16)
        out=kd.cpu_firstbyte_ce(q,student,labels,aligned_mask=np.array([True,True,False]))
        self.assertEqual(out["eligible_positions"],1)
        self.assertEqual(out["invalid_or_unaligned"],2)
        self.assertGreater(out["loss_nats"],0)
        self.assertAlmostEqual(out["teacher_unresolved_mass_avg_eligible"],0.001,places=9)
        for mask in [np.array([True]),np.array([True,True,True,True])]:
            with self.assertRaises(ValueError):
                kd.cpu_firstbyte_ce(q,student,labels,aligned_mask=mask)

    def test_numerical_gradient_matches_aggregated_cross_entropy(self):
        labels=np.array([ord("a"),ord("a"),ord("b"),kd.CHAT_EOT,kd.UNRESOLVED],
                        dtype=np.uint16)
        t=np.zeros((1,kd.TOTAL_EVENTS))
        t[0,ord("a")]=0.43;t[0,ord("b")]=0.3;t[0,kd.CHAT_EOT]=0.27
        z=np.array([[0.4,-0.1,0.9,0.1,-1.2]])
        delta=1e-5
        def loss(xx):return kd.cpu_firstbyte_ce(t,xx,labels)["loss_nats"]
        p=np.exp(z[0]-z.max());p/=p.sum()
        grouped=kd.probs_full_native(z,labels)[0]
        for j,ev in enumerate(labels):
            plus=z.copy();plus[0,j]+=delta
            minus=z.copy();minus[0,j]-=delta
            finite=(loss(plus)-loss(minus))/(2*delta)
            expected = p[j] - (t[0,ev]*p[j]/grouped[ev] if ev != kd.UNRESOLVED else 0.)
            self.assertAlmostEqual(finite,expected,places=8)

    def test_hard_drop_when_source_residual_high(self):
        q=np.zeros((1,kd.TOTAL_EVENTS))
        q[0,1]=0.8;q[0,kd.UNRESOLVED]=0.2
        s=np.array([[0.2,0.1,-0.1]])
        student_ev=np.array([0,1,kd.UNRESOLVED],dtype=np.uint16)
        res=kd.cpu_firstbyte_ce(q,s,student_ev)
        self.assertIsNone(res["loss_nats"])
        self.assertEqual(res["eligible_positions"],0)


class PrivatePinnedReadback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("T64_INSTRUCTION_ROOT"):
            raise unittest.SkipTest("requires private official source files")
        cls.r=Path(os.environ["T64_INSTRUCTION_ROOT"])
        cls.st=Path(os.environ["T64_ULTRA_TOKENIZER"])
        cls.audit=json.loads((cls.r/"firstbyte-001/AUDIT.json").read_text())

    def test_every_source_id_and_checksum_readback(self):
        s,sc,models=kd.pinned_tables(self.r,self.st)
        self.assertEqual(len(s),16384)
        self.assertEqual(s[0],kd.CHAT_EOT)
        self.assertEqual(s[1],kd.UNRESOLVED)
        self.assertEqual(sc["unresolved_ids"],1)
        np.testing.assert_array_equal(s,np.fromfile(self.r/"firstbyte-001/ultra16k-byte-events.u16",dtype="<u2"))
        for slug,p in audit.PINS.items():
            with self.subTest(teacher=slug):
                x=models[slug]["labels"]
                self.assertEqual(len(x),p["output_width"])
                self.assertEqual(x[p["eos_id"]],kd.CHAT_EOT)
                self.assertEqual(models[slug]["counts"]["eot_ids"],1)
                file=self.r/"firstbyte-001"/(slug+"-byte-events.u16")
                np.testing.assert_array_equal(x,np.fromfile(file,dtype="<u2"))
                self.assertEqual(audit.digest(file),
                                 self.audit["teacher_sources"][slug]["source_map_sha256"])
                self.assertEqual(models[slug]["counts"]["unresolved_ids"],
                                 self.audit["teacher_sources"][slug]["source_counts"]["unresolved_ids"])


if __name__=="__main__":
    unittest.main()
