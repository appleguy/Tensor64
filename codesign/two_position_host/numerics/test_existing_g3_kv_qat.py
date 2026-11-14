"""CPU checks of the attention reference used by the experimental G3 trainer."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from experiments.t64_quality.runtime_qat import kv_int8,runtime_attention_reference
from quant_ablation import sha

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=ROOT/'codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2'
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working')

class G3ReferenceTest(unittest.TestCase):
    def test_real_history_output_and_sdpa_surrogate_gradient(self):
        prior=PRIVATE/'b-wza2-later-20261113-v2';out=PRIVATE/'b-wza2-ablation-20261113-v2'
        pins=json.loads((HERE/'quant_ablation_result.json').read_text())
        for name in ('q','k','v'):
            p=prior/f'qat.{name}'
            self.assertEqual(sha(p),pins['input_sha256'][p.name])
        path=out/'c.a';self.assertEqual(sha(path),pins['artifacts_sha256'][path.name])
        q=torch.from_numpy(np.fromfile(prior/'qat.q',np.float32).reshape(1,8,1,64)).repeat(1,1,8,1).requires_grad_()
        k=torch.from_numpy(np.fromfile(prior/'qat.k',np.float32).reshape(1,2,8,64)).requires_grad_()
        v=torch.from_numpy(np.fromfile(prior/'qat.v',np.float32).reshape(1,2,8,64)).requires_grad_()
        actual=runtime_attention_reference(q,k,v)
        np.testing.assert_array_equal(actual[0,:,7,:].detach().numpy(),np.fromfile(path,np.float32).reshape(8,64))
        with torch.no_grad():
            for name,x in [('k',k),('v',v)]:
                code,scale=kv_int8(x);cp=out/f'c.{name}c';sp=out/f'c.{name}s'
                self.assertEqual(sha(cp),pins['artifacts_sha256'][cp.name]);self.assertEqual(sha(sp),pins['artifacts_sha256'][sp.name])
                np.testing.assert_array_equal(code.numpy().astype(np.int8).reshape(2,8,64),np.fromfile(cp,np.int8).reshape(2,8,64))
                np.testing.assert_array_equal(scale.numpy().reshape(2,8),np.fromfile(sp,np.float32).reshape(2,8))
        weight=torch.linspace(-1,1,512).reshape(8,64)
        grads=torch.autograd.grad((actual[0,:,7,:]*weight).sum(),(q,k,v))
        qs=q.detach().clone().requires_grad_();ks=k.detach().clone().requires_grad_();vs=v.detach().clone().requires_grad_()
        surrogate=F.scaled_dot_product_attention(qs,ks.repeat_interleave(4,dim=1),vs.repeat_interleave(4,dim=1),is_causal=True)
        expected=torch.autograd.grad((surrogate[0,:,7,:]*weight).sum(),(qs,ks,vs))
        for a,b in zip(grads,expected):self.assertTrue(torch.equal(a,b));self.assertGreater(float(a.abs().sum()),0)
    def test_g3_kv_quantizer_against_c_boundaries(self):
        prior=json.loads((HERE/'later_attention_result.json').read_text());src=BUILD/'source/benchmarks/n64/e2e_decoder_v1'
        for n in ('e2e_core.c','e2e_core.h','../kernels/kv_store.c','../kernels/t64_kernels.h','../kernels/gemv_i4.c','../kernels/norm_quant.c','../kernels/rope.c','../kernels/attn_gqa.c','../kernels/utils.c'):
            p=src/n;self.assertEqual(sha(p),prior['source_hashes'][str(p)])
        with tempfile.TemporaryDirectory(prefix='b-wza2-g3-kv-',dir=PRIVATE) as d:
            d=Path(d);exe=d/'probe'
            subprocess.run(['cc',*prior['flags'],'-I'+str(src),str(HERE/'quant_ablation_probe.c'),'-lm','-o',str(exe)],check=True)
            k=np.zeros((2,8,64),np.float32);k[0,1,:8]=[127,-127,.5,1.5,2.5,-.5,-1.5,-2.5];k[1,6]=np.linspace(-1e-9,1e-9,64,dtype=np.float32)
            v=k.copy();q=np.zeros((8,64),np.float32)
            for name,x in [('q',q),('k',k),('v',v)]:x.tofile(d/name)
            subprocess.run([str(exe),str(d/'q'),str(d/'k'),str(d/'v'),str(d)],check=True)
            for name,x in [('k',k),('v',v)]:
                code,scale=kv_int8(torch.from_numpy(x));c=np.fromfile(d/f'c.{name}c',np.int8).reshape(2,8,64);s=np.fromfile(d/f'c.{name}s',np.float32).reshape(2,8)
                np.testing.assert_array_equal(code.numpy().astype(np.int8),c);np.testing.assert_array_equal(scale.numpy().reshape(2,8),s)
if __name__=='__main__':unittest.main()
