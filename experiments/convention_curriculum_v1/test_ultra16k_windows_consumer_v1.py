#!/usr/bin/env python3
"""Windows-native integration tests: real torch/memmap/T64CS batch ABI."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import unittest

import numpy as np
import torch

from experiments.convention_curriculum_v1.ultra16k_native_sft_v1 import (
    Ultra16kTrainSampler,verify_native_root)
from experiments.t64_quality.document_masked_sampler_v2 import masked_next_token_nll

ROOT = None


class Native16kBatchTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(ROOT,"--root must be selected")
        self.proof=verify_native_root(ROOT)
        self.s=Ultra16kTrainSampler(ROOT,seq_len=64,seed=3444,allow_unclean_smoke=True)
        self.tokens=np.memmap(ROOT/"train_ultra.bin",mode="r",dtype="<u2")
        self.labels=np.memmap(ROOT/"train_ultra.assistant_mask.bin",mode="r",dtype=np.uint8)

    def test_exact_native_training_abstraction(self):
        self.assertEqual(self.s.sampler.vocab,16384)
        self.assertEqual(self.s.sampler.eos,0)
        self.assertEqual(self.proof["token_count"],len(self.tokens))
        self.assertEqual(self.proof["assistant_loss_targets"],int(self.labels.sum()))

    def test_batch_tokens_masks_left_context_and_documents(self):
        eos_seen=0
        assistant_seen=0
        for _ in range(20):
            x,y,left,n=self.s.batch_with_count(8,torch.device("cpu"))
            self.assertEqual(x.shape,(8,64))
            self.assertEqual(y.shape,(8,64))
            self.assertEqual(left.shape,(8,2))
            self.assertEqual(n,int((y!=-100).sum()))
            for i,m in enumerate(self.s.sampler.last_batch_metadata):
                lo, start, stop=[m[k] for k in ("document_start","token_start","token_stop")]
                self.assertLessEqual(lo,start)
                self.assertLessEqual(start,stop-2)
                self.assertLessEqual(stop,len(self.tokens))
                length=stop-start
                expected_x=np.full(64,0,dtype=np.int64)
                expected_x[:min(length,64)]=self.tokens[start:start+min(length,64)]
                np.testing.assert_array_equal(x[i].numpy(),expected_x)
                expected_y=np.full(64,-100,dtype=np.int64)
                target=np.asarray(self.tokens[start+1:stop],dtype=np.int64)
                mask=np.asarray(self.labels[start+1:stop],dtype=np.uint8)
                expected_y[:len(target)]=np.where(mask==1,target,-100)
                np.testing.assert_array_equal(y[i].numpy(),expected_y)
                prev=min(2,start-lo)
                expected_left=np.full(2,16384,dtype=np.int64)
                if prev:expected_left[2-prev:]=self.tokens[start-prev:start]
                np.testing.assert_array_equal(left[i].numpy(),expected_left)
                eos_seen+=int((expected_y==0).sum())
                assistant_seen+=int((expected_y!=-100).sum())
                self.assertTrue(np.all((expected_y==-100)|(expected_y<16384)))
        self.assertGreater(eos_seen,0)
        self.assertGreater(assistant_seen,0)

    def test_sampler_state_replay_is_exact(self):
        saved=json.loads(json.dumps(self.s.state()))
        a=self.s.batch(5,torch.device("cpu"))
        self.s.set_state(saved)
        b=self.s.batch(5,torch.device("cpu"))
        for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))

    def test_user_token_loss_does_not_affect_nll_or_gradient(self):
        torch.manual_seed(17)
        x,y,left,n=self.s.batch_with_count(3,torch.device("cpu"))
        logits=torch.randn(3,64,16384,requires_grad=True)
        one=masked_next_token_nll(logits,y)
        self.assertTrue(torch.isfinite(one).item())
        one.backward()
        self.assertTrue(torch.all(logits.grad[y==-100]==0).item())
        self.assertTrue(torch.any(logits.grad[y!=-100]!=0).item())
        with torch.no_grad():
            new=logits.detach().clone()
            new[y==-100]=0.0
            two=masked_next_token_nll(new,y)
            self.assertTrue(torch.allclose(one.detach(),two,atol=1e-6,rtol=1e-6))

    def test_unclean_production_path_fails(self):
        with self.assertRaises(PermissionError):
            Ultra16kTrainSampler(ROOT,seq_len=64,seed=1)


def main():
    global ROOT
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    ROOT=a.root
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Native16kBatchTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__=="__main__":
    main()
