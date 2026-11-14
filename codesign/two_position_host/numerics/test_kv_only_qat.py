"""CPU tests for the isolated KV hook, including explicit provenance."""
import io
import subprocess
import numpy as np
import unittest
from unittest import mock
import torch
from codesign.numerics_v1.shared_qat import kv_ste
from codesign.numerics_v1.shared_qat_integration import shared_c_qat
from experiments.t64_quality.t64cs_hybrid import build_model
import kv_only_qat as hook

class ProvenanceTest(unittest.TestCase):
    def test_resume_and_serialized_metadata(self):
        on=hook.resume_mode(None,enabled=True)
        off=hook.resume_mode({},enabled=False)
        self.assertEqual(off.name,hook.OFF)
        saved=on.checkpoint({'weights':torch.tensor([3.])})
        stream=io.BytesIO();torch.save(saved,stream);stream.seek(0)
        loaded=torch.load(stream,map_location='cpu',weights_only=True)
        self.assertEqual(hook.resume_mode(loaded,enabled=True),on)
        for checkpoint,enabled in (({},True),(loaded,False)):
            with self.assertRaisesRegex(ValueError,'mismatch'):hook.resume_mode(checkpoint,enabled=enabled)
            self.assertEqual(hook.resume_mode(checkpoint,enabled=enabled,new_branch=True).name,hook.ON if enabled else hook.OFF)
        with self.assertRaisesRegex(ValueError,'conflicts'):off.checkpoint(loaded)
        with self.assertRaisesRegex(ValueError,'unknown'):hook.resume_mode({hook.KEY:'future'},enabled=False)
        with self.assertRaises(TypeError):hook.resume_mode({},enabled=1)
        self.assertNotIn(hook.KEY,{})

class IsolationTest(unittest.TestCase):
    def model(self,qat=True,shared=True,gate=False):
        torch.manual_seed(17)
        m=build_model(dict(vocab_size=64,d_model=128,n_heads=2,n_kv_heads=1,head_dim=64,max_seq_len=8,
            n_physical_layers=1,loops=2,shared_ffn_hidden=128,num_experts=2,use_moe=False,use_engram=False,
            kv_share_loops=shared,attn_headwise_gate=gate))
        m.enable_qat(qat);m.set_qat_scale('q15');m.train();return m
    def test_identity_control_and_restoration(self):
        mode=hook.resume_mode(None,enabled=True);ids=torch.tensor([[0,5,9,11]])
        for qat in (False,True):
            for shared in (False,True):
                for gate in (False,True):
                    with self.subTest(qat=qat,shared=shared,gate=gate):
                        m=self.model(qat,shared,gate)
                        with torch.no_grad():before=m(ids)[0].clone()
                        with mock.patch.object(hook,'kv_ste',side_effect=lambda x:x) as identity:
                            with hook.kv_only_qat(m,mode=mode),torch.no_grad():actual=m(ids)[0]
                        self.assertEqual(identity.call_count,2 if shared else 4)
                        self.assertTrue(torch.equal(before,actual))
                        with torch.no_grad():after=m(ids)[0]
                        self.assertTrue(torch.equal(before,after))
                        self.assertNotIn('_opt_attention',m.blocks[0].attn.__dict__)
    def test_kv_gradient_and_state(self):
        m=self.model();ids=torch.tensor([[0,5,9,11]]);state={k:v.clone() for k,v in m.state_dict().items()}
        mode=hook.resume_mode(None,enabled=True)
        self.assertIs(hook.kv_ste,kv_ste)
        with mock.patch.object(hook,'kv_ste',wraps=kv_ste) as fake:
            with hook.kv_only_qat(m,mode=mode):
                out=m(ids)[0];self.assertEqual(fake.call_count,2)
                out.square().mean().backward()
        for p in (m.blocks[0].attn.k_proj.weight,m.blocks[0].attn.v_proj.weight):
            self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)
        self.assertEqual(set(state),set(m.state_dict()))
        for k,v in m.state_dict().items():self.assertTrue(torch.equal(v,state[k]),k)
    def test_hook_vectors_against_compiled_c(self):
        from test_existing_kv_qat import CacheForwardTest
        CacheForwardTest.setUpClass()
        try:
            m=self.model();captured=[]
            def capture(x):
                out=kv_ste(x);captured.append((x.detach().numpy().copy(),out.detach().numpy().copy()));return out
            with mock.patch.object(hook,'kv_ste',side_effect=capture):
                with hook.kv_only_qat(m,mode=hook.resume_mode(None,enabled=True)),torch.no_grad():m(torch.tensor([[0,5,9,11]]))
            self.assertEqual(len(captured),2)
            directory=CacheForwardTest.out
            np.zeros((8,64),np.float32).tofile(directory/'q')
            for (x,_),name in zip(captured,('k','v')):
                padded=np.zeros((2,8,64),np.float32);padded.reshape(-1,64)[:len(x)]=x;padded.tofile(directory/name)
            subprocess.run([str(CacheForwardTest.exe),str(directory/'q'),str(directory/'k'),str(directory/'v'),str(directory)],check=True)
            for (x,y),name in zip(captured,('k','v')):
                codes=np.fromfile(directory/('c.'+name+'c'),np.int8).reshape(-1,64)[:len(x)]
                scales=np.fromfile(directory/('c.'+name+'s'),np.float32).reshape(-1)[:len(x)]
                np.testing.assert_array_equal(y,codes.astype(np.float32)*scales[:,None])
        finally:CacheForwardTest.tearDownClass()
    def test_conflict_and_exception_cleanup(self):
        m=self.model();mode=hook.resume_mode(None,enabled=True);attn=m.blocks[0].attn
        with self.assertRaisesRegex(RuntimeError,'forced'):
            with hook.kv_only_qat(m,mode=mode):raise RuntimeError('forced')
        self.assertNotIn('_opt_attention',attn.__dict__)
        with hook.kv_only_qat(m,mode=mode):
            with self.assertRaisesRegex(ValueError,'already installed'):
                with hook.kv_only_qat(m,mode=mode):pass
        with shared_c_qat(m):
            with self.assertRaises(ValueError):
                with hook.kv_only_qat(m,mode=mode):pass
        with self.assertRaisesRegex(ValueError,'explicit enabled'):
            with hook.kv_only_qat(m,mode=hook.resume_mode(None,enabled=False)):pass
        m.compile_block=True
        with self.assertRaisesRegex(ValueError,'compiled'):
            with hook.kv_only_qat(m,mode=mode):pass
        m.compile_block=False;m.bfloat16()
        with self.assertRaisesRegex(ValueError,'float32'):
            with hook.kv_only_qat(m,mode=mode):pass

if __name__=='__main__':unittest.main()
