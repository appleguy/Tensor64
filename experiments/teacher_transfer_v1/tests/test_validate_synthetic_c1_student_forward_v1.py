#!/usr/bin/env python3
"""End-to-end full-width synthetic C1 scorer/shard/student-forward regression."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(REPO/"experiments/teacher_transfer_v1"))
from experiments.teacher_transfer_v1 import validate_synthetic_c1_student_forward_v1 as work

class ExactMaskSafety(unittest.TestCase):
    def test_native_bytes_must_decode_as_individual_u8_flags(self):
        flags=bytes([0,0,1,0,1,1,0])
        # Regression: np.asarray(bytes, dtype=bool) -> scalar True.
        bad=np.asarray(flags,dtype=bool)
        self.assertEqual(bad.shape,())
        decoded=np.frombuffer(flags,dtype=np.uint8).astype(bool)
        self.assertEqual(decoded.shape,(7,))
        self.assertEqual(decoded.tolist(),[False,False,True,False,True,True,False])
        labels=torch.arange(7)[None,:].clone()
        labels[0,torch.from_numpy(~decoded)]=-100
        self.assertEqual(int((labels!=-100).sum()),3)
        self.assertEqual(int((labels==-100).sum()),4)

class ActualC1ShardsForwardOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a=os.getenv("T64_INSTRUCTION_ROOT")
        b=os.getenv("T64_C1_SOURCE")
        if not (a and b):raise unittest.SkipTest("private verified source not provided")
        cls.r=Path(a);cls.c1=Path(b)

    def test_real_native_student_21_records_both_fullwidth_mock_sources(self):
        cases=[
          ("nemotron","nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",632),
          ("lfm","LiquidAI/LFM2.5-8B-A1B",639)
        ]
        for slug,model,expected in cases:
            with self.subTest(model=slug):
                inp=self.r/f"SYNTHETIC_C1_TARGETS_{slug}-001"
                receipt,positions,mask,q=work.load_shard(inp,model)
                self.assertEqual(int(mask.sum()),expected)
                self.assertEqual(len(positions),expected+21)
                self.assertTrue(np.all(np.isfinite(q)))
                self.assertTrue(np.allclose(q.sum(axis=1),1,atol=1e-5))
                with tempfile.TemporaryDirectory() as td:
                    out=Path(td)/"SCRATCH_FORWARD_NO_OPTIMIZER.json"
                    work.run(self.c1,self.r,inp,model,out)
                    result=json.loads(out.read_text())
                    self.assertTrue(result["no_grad_no_backward"])
                    self.assertEqual(result["optimizer_steps"],0)
                    self.assertEqual(result["total_student_doc_records"],21)
                    self.assertEqual(result["student_masked_supervised_labels_including_CE_EOL_EOS"],733)
                    self.assertEqual(result["actual_byte_target_position_count"],expected)
                    self.assertFalse(result["source_data_fed_to_student_optimizer"])
                    self.assertFalse(result["real_teacher_full_logit_inference"])
                    with self.assertRaises(FileExistsError):
                        work.run(self.c1,self.r,inp,model,out)

if __name__=="__main__":
    unittest.main()
