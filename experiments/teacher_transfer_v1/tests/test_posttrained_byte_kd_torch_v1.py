#!/usr/bin/env python3
"""Torch numerical/gradient tests; no teacher weights, C1 student training or GPU."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import posttrained_byte_kd_torch_v1 as kd

def sample(num=3):
    torch.manual_seed(101)
    student=torch.randn((1,num,kd.VOCAB),dtype=torch.float32,requires_grad=True)
    teacher=torch.zeros((1,num,258),dtype=torch.float32)
    teacher[...,ord("a")]=0.5
    teacher[...,ord("b")]=0.498
    teacher[...,256]=0.001
    teacher[...,257]=0.001
    mapping=torch.arange(kd.VOCAB,dtype=torch.long)%256
    mapping[0]=256
    mapping[1]=257
    return student,teacher,mapping

class ByteKDLoss(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_event_projection_full_vocab_and_gradient(self):
        student,teacher,mapping=sample()
        event=kd.student_event_probs(student,mapping)
        self.assertEqual(event.shape,(1,3,258))
        self.assertTrue(torch.allclose(event.sum(-1),torch.ones(1,3),atol=2e-5))
        self.assertTrue(torch.all(event[...,257]>0).item())
        self.assertTrue(torch.all(event[...,256]>0).item())
        event[0,0,ord("a")].backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(student.grad.abs().sum().item(),0)

    def test_conditional_byte_loss_ignores_eot_at_student_head(self):
        student,teacher,mapping=sample()
        eligible=torch.tensor([[True,False,True]])
        loss,receipt=kd.ordinary_byte_kd(student,teacher,eligible,mapping)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(receipt.admitted,2)
        self.assertEqual(receipt.not_source_aligned,1)
        self.assertAlmostEqual(receipt.mean_teacher_special_mass,0.002,places=5)
        loss.backward()
        self.assertEqual(student.grad[0,1].abs().sum().item(),0)
        self.assertGreater(student.grad[0,0].abs().sum().item(),0)
        # Conditional ordinary-byte loss must not reward an EOS
        # interpretation that differs across native role serializations.
        self.assertLess(abs(student.grad[0,0,0].item()),1e-6)

    def test_high_teacher_eot_or_unmatched_rejected(self):
        student,teacher,mapping=sample(2)
        teacher[0,1,ord("a")]-=0.3
        teacher[0,1,256]+=0.3
        loss,receipt=kd.ordinary_byte_kd(student,teacher,
            torch.tensor([[True,True]]),mapping)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(receipt.admitted,1)
        self.assertEqual(receipt.rejected_special_mass,1)
        with self.assertRaises(ValueError):
            kd.ordinary_byte_kd(student,teacher,torch.tensor([[False,True]]),mapping)

    def test_zero_dose_and_invalid_data_fail_closed(self):
        student,teacher,mapping=sample()
        with self.assertRaises(ValueError):
            kd.ordinary_byte_kd(student,teacher,torch.zeros(1,3,dtype=torch.bool),mapping)
        with self.assertRaises(ValueError):
            kd.ordinary_byte_kd(student,teacher,torch.ones(1,4,dtype=torch.bool),mapping)
        bad=teacher.clone();bad[0,0,ord("a")]+=0.1
        with self.assertRaises(ValueError):
            kd.ordinary_byte_kd(student,bad,torch.ones(1,3,dtype=torch.bool),mapping)

    def test_combined_ce_must_mask_user_and_eos(self):
        student,teacher,mapping=sample(5)
        labels=torch.tensor([[12,-100,14,0,27]],dtype=torch.long)
        eligible=torch.tensor([[True,False,True,False,False]])
        loss,receipt=kd.combined_assistant_ce_byte_kd(
            student,labels,teacher,eligible,mapping,kd_weight=0.25)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(receipt["nonzero_kd_dose"],2)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertEqual(student.grad[0,1].abs().sum().item(),0)
        self.assertGreater(student.grad[0,3].abs().sum().item(),0)
        bad=eligible.clone();bad[0,1]=True
        with self.assertRaises(ValueError):
            kd.combined_assistant_ce_byte_kd(student,labels,teacher,bad,mapping)
        bad=eligible.clone();bad[0,3]=True
        with self.assertRaises(ValueError):
            kd.combined_assistant_ce_byte_kd(student,labels,teacher,bad,mapping)
        # Matched CE control completely ignores teacher probabilities.
        ctrl,rec=kd.combined_assistant_ce_byte_kd(
            student,labels,teacher+100,eligible,mapping,kd_weight=0)
        self.assertEqual(rec["nonzero_kd_dose"],0)
        self.assertAlmostEqual(ctrl.detach().item(),receipt["assistant_ce_nats"],places=4)

    def test_stable_float32_with_bfloat16_student_output(self):
        student,teacher,mapping=sample(1)
        bf=student.detach().bfloat16().requires_grad_()
        loss,receipt=kd.ordinary_byte_kd(bf,teacher,
                         torch.tensor([[True]]),mapping)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(bf.grad.float()).all())

    def test_numpy_scalar_reference(self):
        student,teacher,mapping=sample(1)
        p=kd.student_event_probs(student,mapping).detach().numpy()[0,0,:256]
        q=teacher.detach().numpy()[0,0,:256]
        expected=-np.sum((q/q.sum())*np.log(p/p.sum()))
        actual,receipt=kd.ordinary_byte_kd(student,teacher,
                    torch.tensor([[True]]),mapping)
        self.assertAlmostEqual(float(expected),actual.item(),places=5)
        self.assertEqual(receipt.admitted,1)

class PrivateEventMap(unittest.TestCase):
    def test_load_actual_production_ultra_16k_event_map(self):
        root=os.getenv("T64_INSTRUCTION_ROOT")
        if not root: self.skipTest("private map unavailable")
        file=Path(root)/"firstbyte-001/ultra16k-byte-events.u16"
        mapping=kd.load_pinned_student_map(file)
        self.assertEqual(mapping.shape,(16384,))
        self.assertEqual(int(mapping[0]),256)
        self.assertEqual(int(mapping[1]),257)
        raw=file.read_bytes()
        with __import__("tempfile").TemporaryDirectory() as temp:
            changed=Path(temp)/"bad.u16"
            changed.write_bytes(raw+b"\0")
            with self.assertRaises(ValueError):
                kd.load_pinned_student_map(changed)

if __name__=="__main__":
    unittest.main()
