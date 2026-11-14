"""Pinned archived C cache vs the existing shared-C QAT integration."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import numpy as np
import torch
from codesign.numerics_v1.shared_qat import kv_quantize,kv_ste
from codesign.numerics_v1.shared_qat_integration import shared_c_qat
import codesign.numerics_v1.shared_qat_integration as integration
from experiments.t64_quality.t64cs_hybrid import build_model

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=ROOT/'codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2'
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working')

class CacheForwardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from quant_ablation import sha
        cls.tmp=tempfile.TemporaryDirectory(prefix='b-wza2-existing-kv-',dir=PRIVATE);cls.out=Path(cls.tmp.name)
        prior=json.loads((HERE/'later_attention_result.json').read_text());src=BUILD/'source/benchmarks/n64/e2e_decoder_v1'
        for n in ('e2e_core.c','e2e_core.h','../kernels/kv_store.c','../kernels/t64_kernels.h','../kernels/gemv_i4.c','../kernels/norm_quant.c','../kernels/rope.c','../kernels/attn_gqa.c','../kernels/utils.c'):
            p=src/n
            if prior['source_hashes'].get(str(p))!=sha(p):raise RuntimeError('C source pin '+str(p))
        cls.exe=cls.out/'probe'
        subprocess.run(['cc',*prior['flags'],'-I'+str(src),str(HERE/'quant_ablation_probe.c'),'-lm','-o',str(cls.exe)],check=True)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_c_codes_scales_and_ste_boundary_ties_zero(self):
        rng=np.random.default_rng(20261113)
        k=rng.normal(size=(2,8,64)).astype(np.float32);v=rng.normal(size=(2,8,64)).astype(np.float32)
        k[0,0]=0;k[0,1]=0;k[0,1,:11]=[127,.5,1.5,2.5,-.5,-1.5,-2.5,-127,np.nextafter(np.float32(.5),np.float32(0)),np.nextafter(np.float32(.5),np.float32(1)),np.float32(1e-40)]
        k[0,2]=np.linspace(-1e-9,1e-9,64,dtype=np.float32);v[1,7]=k[0,1]*np.float32(.5);v[1,6]=0
        np.zeros((8,64),np.float32).tofile(self.out/'q');k.tofile(self.out/'k');v.tofile(self.out/'v')
        subprocess.run([str(self.exe),str(self.out/'q'),str(self.out/'k'),str(self.out/'v'),str(self.out)],check=True)
        for x,label in [(k,'k'),(v,'v')]:
            tensor=torch.from_numpy(x).reshape(-1,64);codes,scales=kv_quantize(tensor)
            cc=np.fromfile(self.out/f'c.{label}c',np.int8).reshape(-1,64)
            cs=np.fromfile(self.out/f'c.{label}s',np.float32).reshape(-1)
            np.testing.assert_array_equal(codes.numpy(),cc);np.testing.assert_array_equal(scales.numpy(),cs)
            np.testing.assert_array_equal(kv_ste(tensor).numpy(),cc.astype(np.float32)*cs[:,None])
        np.testing.assert_array_equal(np.fromfile(self.out/'c.kc',np.int8).reshape(2,8,64)[0,1,:8],[127,0,2,2,0,-2,-2,-127])
    def test_captured_real_qat_history_matches_prior_c(self):
        from quant_ablation import sha
        root=PRIVATE/'b-wza2-later-20261113-v2';out=PRIVATE/'b-wza2-ablation-20261113-v2'
        result=json.loads((HERE/'quant_ablation_result.json').read_text())
        if sha(root/'result.json')!=result['prior_receipt_sha256']:raise ValueError('prior receipt pin')
        for name in ('k','v'):
            inp=root/f'qat.{name}'
            if sha(inp)!=result['input_sha256'][inp.name]:raise ValueError('input pin')
            x=torch.from_numpy(np.fromfile(inp,np.float32).reshape(-1,64));codes,scale=kv_quantize(x)
            for suffix,got in ((f'{name}c',codes.numpy()),(f'{name}s',scale.numpy())):
                path=out/f'c.{suffix}'
                if sha(path)!=result['artifacts_sha256'][path.name]:raise ValueError('C artifact pin')
                np.testing.assert_array_equal(got,np.fromfile(path,got.dtype).reshape(got.shape))
            self.assertTrue(torch.equal(kv_ste(x),codes.float()*scale[:,None]))
    def test_ste_exact_identity_gradient(self):
        torch.manual_seed(123);x=torch.randn(12,64,requires_grad=True);weights=torch.randn_like(x)
        codes,scale=kv_quantize(x.detach());y=kv_ste(x)
        self.assertTrue(torch.equal(y,codes.float()*scale[:,None]))
        (y*weights).sum().backward();self.assertTrue(torch.equal(x.grad,weights))
    def test_other_model_simulator_does_not_match_small_value_or_ste(self):
        from experiments.t64_quality.model import simulate_int8_kv
        x=torch.full((1,1,1,64),1e-9,requires_grad=True)
        out=simulate_int8_kv(x);expected=kv_ste(x.reshape(-1,64)).reshape_as(x)
        self.assertTrue(torch.all(out==0));self.assertTrue(torch.all(expected>0))
        out.sum().backward();self.assertTrue(torch.all(x.grad==0))
    def test_declared_cpu_float32_and_nonfinite_limits(self):
        for x in [torch.full((2,64),float('nan')),torch.ones((2,64),dtype=torch.bfloat16),torch.ones((64,))]:
            with self.assertRaises(ValueError):kv_ste(x)

class ModelIntegrationTest(unittest.TestCase):
    def model(self):
        torch.manual_seed(17)
        m=build_model(dict(vocab_size=64,d_model=128,n_heads=2,n_kv_heads=1,head_dim=64,max_seq_len=8,
            n_physical_layers=1,loops=2,shared_ffn_hidden=128,num_experts=2,use_moe=False,use_engram=False,kv_share_loops=True))
        m.enable_qat(True);m.set_qat_scale('q15');m.train();return m
    def test_default_off_shared_loop_and_gradients(self):
        m=self.model();ids=torch.tensor([[0,5,9,11]]);state={k:v.clone() for k,v in m.state_dict().items()}
        with mock.patch.object(integration,'kv_ste',wraps=kv_ste) as inactive:
            with torch.no_grad():before=m(ids)[0].clone()
            self.assertEqual(inactive.call_count,0)
        self.assertNotIn('_opt_attention',m.blocks[0].attn.__dict__)
        with mock.patch.object(integration,'kv_ste',wraps=kv_ste) as fake:
            with shared_c_qat(m):
                actual=m(ids)[0];self.assertEqual(fake.call_count,2,'shared loop must reuse first-pass K/V')
                self.assertFalse(torch.equal(before,actual));actual.square().mean().backward()
                for p in (m.blocks[0].attn.k_proj.weight,m.blocks[0].attn.v_proj.weight):
                    self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)
        self.assertNotIn('_opt_attention',m.blocks[0].attn.__dict__)
        self.assertEqual(set(state),set(m.state_dict()))
        for name,t in m.state_dict().items():self.assertTrue(torch.equal(t,state[name]),name)
        with torch.no_grad():after=m(ids)[0]
        self.assertTrue(torch.equal(before,after))
    def test_context_cleanup_and_conflicts(self):
        m=self.model();attn=m.blocks[0].attn
        with self.assertRaisesRegex(RuntimeError,'forced'):
            with shared_c_qat(m):raise RuntimeError('forced')
        self.assertNotIn('_opt_attention',attn.__dict__)
        existing=lambda *args:None;attn._opt_attention=existing
        with self.assertRaisesRegex(ValueError,'already installed'):
            with shared_c_qat(m):pass
        self.assertIs(attn._opt_attention,existing)
    def test_qat_required(self):
        m=self.model();m.enable_qat(False)
        with shared_c_qat(m),self.assertRaisesRegex(ValueError,'requires qat=True'):m(torch.tensor([[0,5,9,11]]))
if __name__=='__main__':unittest.main()
