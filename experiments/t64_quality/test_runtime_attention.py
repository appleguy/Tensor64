"""Compare the attention reference directly to the shared CPU runtime."""
import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from experiments.t64_quality.runtime_qat import _attention_dot_fp64, runtime_attention_reference, runtime_attention_block_reference

ROOT = Path(__file__).resolve().parents[2]

class RuntimeAttentionTest(unittest.TestCase):
    def test_attention_matches_actual_c_and_has_gradient(self):
        # Include the translation unit to exercise its actual static attention
        # and the actual CPU backend and KV store, not a copied oracle formula.
        src = ROOT / 'benchmarks/n64/e2e_decoder_v1/e2e_core.c'
        wrapper = '''#include <stdlib.h>\n#include "''' + str(src) + '''"\n
int probe(const float *q, const float *k, const float *v, unsigned count, float *out) {
 e_state *s=calloc(1,sizeof(*s)); if(!s) return 0;
 for(unsigned p=0;p<count;p++) {
  s->pos=p; memcpy(s->q,q+p*512,512*sizeof(float));
  if(!t64_kv_store_ctx(k+p*128,v+p*128,2,64,E_CTX,p,
      (int8_t*)s->kc[0],(float*)s->ks[0],(int8_t*)s->vc[0],(float*)s->vs[0]) ||
     !attention(s,&e_cpu_backend,0)) {free(s);return 0;}
  memcpy(out+p*512,s->a,512*sizeof(float));
 }
 free(s); return 1;
}'''
        with tempfile.TemporaryDirectory() as td:
            c=Path(td)/'probe.c'; lib=Path(td)/'probe.so'; c.write_text(wrapper)
            subprocess.run(['cc','-shared','-fPIC','-O2','-ffp-contract=off',str(c),'-lm','-o',str(lib)],check=True)
            dll=ctypes.CDLL(str(lib)); pf=ctypes.POINTER(ctypes.c_float)
            dll.probe.argtypes=[pf,pf,pf,ctypes.c_uint,pf]; dll.probe.restype=ctypes.c_int
            rng=np.random.default_rng(1996); n=18
            q=rng.normal(size=(n,8,64)).astype(np.float32)
            k=rng.normal(size=(n,2,64)).astype(np.float32)
            v=rng.normal(size=(n,2,64)).astype(np.float32)
            out=np.zeros_like(q)
            self.assertEqual(dll.probe(q.ctypes.data_as(pf),k.ctypes.data_as(pf),v.ctypes.data_as(pf),n,out.ctypes.data_as(pf)),1)
            qt=torch.tensor(q.transpose(1,0,2)[None],requires_grad=True)
            kt=torch.tensor(k.transpose(1,0,2)[None],requires_grad=True)
            vt=torch.tensor(v.transpose(1,0,2)[None],requires_grad=True)
            got=runtime_attention_reference(qt,kt,vt)
            np.testing.assert_allclose(got.detach().numpy()[0].transpose(1,0,2),out,rtol=0,atol=1e-5)
            got.sum().backward()
            for x in (qt,kt,vt):
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(x.grad.abs().sum().item(),0)

    def test_fp64_dot_matches_int64_at_both_attention_bounds(self):
        rng = torch.Generator().manual_seed(1996)
        for n, qmax in ((64, 8191), (256, 32767)):
            lhs = torch.randint(-qmax, qmax + 1, (1, 8, 4, n), generator=rng)
            rhs = torch.randint(-127, 128, (1, 8, n, 5), generator=rng)
            lhs[..., 0, :] = qmax
            rhs[..., 0] = 127
            rhs[..., 1] = -127
            want = torch.matmul(lhs, rhs).float()
            self.assertTrue(torch.equal(_attention_dot_fp64(lhs, rhs), want))
            if torch.cuda.is_available():
                actual = _attention_dot_fp64(lhs.cuda(), rhs.cuda()).cpu()
                self.assertTrue(torch.equal(actual, want))

    def test_projected_attention_backward(self):
        from types import SimpleNamespace
        from experiments.t64_quality.model import T64Q1Attention
        cfg = SimpleNamespace(n_heads=8, n_kv_heads=2, head_dim=64, d_model=512)
        attn = T64Q1Attention(cfg)
        x = torch.randn(1, 2, 512, requires_grad=True)
        out = runtime_attention_block_reference(attn, x, torch.ones(2, 64), torch.zeros(2, 64))
        self.assertEqual(tuple(out.shape), (1, 2, 512))
        out.square().sum().backward()
        for p in (x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, attn.o_proj.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

if __name__ == '__main__': unittest.main()
