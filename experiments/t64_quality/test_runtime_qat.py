"""Compare the reference STE primitives to the actual shared C kernels."""
import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from experiments.t64_quality.runtime_qat import act_q13, kv_int8, ste_dequant, q6_gemv_codes, runtime_linear_reference, runtime_swiglu_reference, runtime_rmsnorm_reference, runtime_swiglu_block_reference, runtime_engram_epilogue_reference, runtime_router_reference

ROOT = Path(__file__).resolve().parents[2]
class Quant(ctypes.Structure):
    _fields_ = [('act', ctypes.POINTER(ctypes.c_int16)), ('sums', ctypes.POINTER(ctypes.c_int32)),
                ('scale', ctypes.c_float), ('cols', ctypes.c_uint)]

class Mat(ctypes.Structure):
    _fields_ = [('rows', ctypes.c_uint), ('cols', ctypes.c_uint), ('codes', ctypes.POINTER(ctypes.c_uint8)), ('scales', ctypes.POINTER(ctypes.c_uint8))]

class RuntimeQATTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        lib = Path(cls.tmp.name) / 'kernels.so'
        src = ROOT / 'benchmarks/n64/kernels'
        subprocess.run(['cc', '-shared', '-fPIC', '-O2', '-ffp-contract=off', str(src/'norm_quant.c'),
                        str(src/'kv_store.c'), str(src/'gemv_i4.c'), str(src/'swiglu.c'), '-lm', '-o', str(lib)], check=True)
        cls.lib = ctypes.CDLL(str(lib))
        cls.lib.t64_quantize_act.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_uint, ctypes.POINTER(Quant)]
        cls.lib.t64_quantize_act.restype = ctypes.c_bool
        cls.lib.t64_gemv_i4_q6.argtypes = [ctypes.POINTER(Mat), ctypes.POINTER(Quant), ctypes.POINTER(ctypes.c_int32)]
        cls.lib.t64_gemv_i4_q6.restype = ctypes.c_bool
        cls.lib.t64_gemv_i4_f32.argtypes = [ctypes.POINTER(Mat), ctypes.POINTER(Quant), ctypes.POINTER(ctypes.c_float)]
        cls.lib.t64_gemv_i4_f32.restype = ctypes.c_bool
        cls.lib.t64_kv_store_ctx.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float)]
        cls.lib.t64_kv_store_ctx.restype = ctypes.c_bool

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_q13_matches_c_and_ste(self):
        rng = np.random.default_rng(1996)
        for a in [np.zeros(128, np.float32), rng.normal(size=128).astype(np.float32),
                  np.linspace(-1, 1, 128, dtype=np.float32)]:
            arr = (ctypes.c_int16 * 128)(); sums = (ctypes.c_int32 * 2)()
            q = Quant(arr, sums, 0, 0)
            self.assertTrue(self.lib.t64_quantize_act(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 128, ctypes.byref(q)))
            x = torch.tensor(a, requires_grad=True); codes, scale = act_q13(x)
            np.testing.assert_array_equal(codes.detach().numpy(), np.asarray(arr))
            self.assertEqual(scale.item(), q.scale)
            ste_dequant(x, codes, scale).sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_nonfinite_activation_rejected(self):
        with self.assertRaises(RuntimeError):
            act_q13(torch.tensor([float("nan")]))

    def test_q6_matches_c_with_negative_floor(self):
        from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles
        rng = np.random.default_rng(42)
        weights = rng.integers(-8, 8, size=(16,128), dtype=np.int8)
        scales = rng.integers(0, 32768, size=(2,2), dtype=np.int64)
        act = rng.integers(-8191,8192,size=128,dtype=np.int16)
        cb, sb = pack_tiles(weights, scales)
        cbuf = (ctypes.c_uint8 * len(cb)).from_buffer_copy(cb)
        sbuf = (ctypes.c_uint8 * len(sb)).from_buffer_copy(sb)
        avec = (ctypes.c_int16 * 128)(*act); sums=(ctypes.c_int32 * 2)()
        mat=Mat(16,128,cbuf,sbuf); q=Quant(avec,sums,1.0,128); out=(ctypes.c_int32 * 16)()
        self.assertTrue(self.lib.t64_gemv_i4_q6(ctypes.byref(mat),ctypes.byref(q),out))
        got = q6_gemv_codes(torch.from_numpy(act),torch.from_numpy(weights),torch.from_numpy(scales))
        np.testing.assert_array_equal(got.numpy(),np.asarray(out))

    def test_linear_matches_exported_c_and_gradients(self):
        from experiments.t64_quality.export_tile_bits_v1 import pack_tiles_q15
        rng = np.random.default_rng(51)
        weights = (rng.normal(size=(16,128)) * .1).astype(np.float32)
        values = rng.normal(size=(3,128)).astype(np.float32)
        blob = pack_tiles_q15(weights); cb, sb = blob[:1024], blob[1024:]
        cbuf = (ctypes.c_uint8 * len(cb)).from_buffer_copy(cb)
        sbuf = (ctypes.c_uint8 * len(sb)).from_buffer_copy(sb)
        mat = Mat(16, 128, cbuf, sbuf)
        expected = []
        for a in values:
            arr = (ctypes.c_int16 * 128)(); sums=(ctypes.c_int32 * 2)(); q=Quant(arr,sums,0,0)
            self.assertTrue(self.lib.t64_quantize_act(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),128,ctypes.byref(q)))
            out=(ctypes.c_float * 16)()
            self.assertTrue(self.lib.t64_gemv_i4_f32(ctypes.byref(mat),ctypes.byref(q),out))
            expected.append(list(out))
        x=torch.tensor(values,requires_grad=True); w=torch.tensor(weights,requires_grad=True)
        got=runtime_linear_reference(x,w)
        np.testing.assert_array_equal(got.detach().numpy(),np.asarray(expected,dtype=np.float32))
        got.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all())
        self.assertGreater(w.grad.abs().sum().item(),0)

    def test_router_matches_c_and_ste(self):
        wrapper = Path(self.tmp.name) / 'router_probe.c'; lib = Path(self.tmp.name) / 'router_probe.so'
        header = ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h'
        kernels = ROOT / 'benchmarks/n64/kernels/t64_kernels.h'
        wrapper.write_text('#include "' + str(kernels) + '"\nfloat e_expf(float x){return t64_expf(x);}\n#include "' + str(header) + '"\nint probe(const float *a,const float *x,float *scratch,unsigned char *id,float *g){return g3_trained_route(a,512,1,10,x,1,1e-6f,scratch,id,g);}\n')
        subprocess.run(['cc', '-shared', '-fPIC', '-O2', '-ffp-contract=off', str(wrapper), '-lm', '-o', str(lib)], check=True)
        dll=ctypes.CDLL(str(lib)); pf=ctypes.POINTER(ctypes.c_float)
        dll.probe.argtypes=[pf,pf,pf,ctypes.POINTER(ctypes.c_uint8),pf]; dll.probe.restype=ctypes.c_int
        rng=np.random.default_rng(1996); x=rng.normal(size=512).astype(np.float32)
        w=rng.normal(size=(10,512)).astype(np.float32); asset=np.concatenate([x,np.ones(512,dtype=np.float32),w.ravel()])
        scratch=np.empty(512,np.float32); idx=ctypes.c_uint8(); gate=ctypes.c_float()
        self.assertEqual(dll.probe(asset.ctypes.data_as(pf),x.ctypes.data_as(pf),scratch.ctypes.data_as(pf),ctypes.byref(idx),ctypes.byref(gate)),1)
        xt=torch.tensor(x[None],requires_grad=True); wt=torch.tensor(w,requires_grad=True)
        logits,probs=runtime_router_reference(xt,wt)
        self.assertEqual(probs.argmax().item(),idx.value)
        self.assertEqual(probs[0,idx.value].item(),gate.value)
        (logits.sum()+probs[0,idx.value]).backward()
        self.assertTrue(torch.isfinite(xt.grad).all() and torch.isfinite(wt.grad).all())
        with self.assertRaises(RuntimeError): runtime_router_reference(torch.zeros(1,512),torch.zeros(10,512))

    def test_engram_epilogue_matches_c_and_ste(self):
        wrapper = Path(self.tmp.name) / 'engram_probe.c'
        lib = Path(self.tmp.name) / 'engram_probe.so'
        header = ROOT / 'benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h'
        wrapper.write_text('#include "' + str(header) + '"\nvoid probe(const float *x,const int32_t *q,float s,const float *h,const float *k,float *o){x5r_epilogue(x,q,s,h,k,o); }\n')
        subprocess.run(['cc', '-shared', '-fPIC', '-O2', '-ffp-contract=off', str(wrapper), str(ROOT/'benchmarks/n64/kernels/norm_quant.c'), '-lm', '-o', str(lib)], check=True)
        dll = ctypes.CDLL(str(lib)); pf = ctypes.POINTER(ctypes.c_float); pi = ctypes.POINTER(ctypes.c_int32)
        dll.probe.argtypes = [pf, pi, ctypes.c_float, pf, pf, pf]
        rng = np.random.default_rng(1996)
        x = rng.normal(size=512).astype(np.float32)
        q = rng.integers(-100000, 100000, size=1024, dtype=np.int32)
        h = rng.normal(size=512).astype(np.float32); k = rng.normal(size=512).astype(np.float32)
        scale = np.float32(.005); out = np.empty(512, dtype=np.float32)
        dll.probe(x.ctypes.data_as(pf), q.ctypes.data_as(pi), scale, h.ctypes.data_as(pf), k.ctypes.data_as(pf), out.ctypes.data_as(pf))
        xt = torch.tensor(x, requires_grad=True); ht = torch.tensor(h, requires_grad=True); kt = torch.tensor(k, requires_grad=True)
        kv = torch.tensor(q.astype(np.float32) * (scale / np.float32(64)), requires_grad=True)
        result, gate = runtime_engram_epilogue_reference(xt, kv[:512], kv[512:], ht, kt)
        np.testing.assert_array_equal(result.detach().numpy(), out)
        (result.sum() + gate.sum()).backward()
        for v in (xt, ht, kt, kv): self.assertTrue(torch.isfinite(v.grad).all())

    def test_rmsnorm_matches_c_and_ste(self):
        rng = np.random.default_rng(101)
        values = rng.normal(size=(3, 512)).astype(np.float32)
        gamma = rng.normal(size=512).astype(np.float32)
        expected = np.empty_like(values)
        pf = ctypes.POINTER(ctypes.c_float)
        self.lib.t64_rmsnorm.argtypes = [pf, pf, ctypes.c_uint, pf]
        for x, y in zip(values, expected):
            self.lib.t64_rmsnorm(x.ctypes.data_as(pf), gamma.ctypes.data_as(pf), 512, y.ctypes.data_as(pf))
        x, g = torch.tensor(values, requires_grad=True), torch.tensor(gamma, requires_grad=True)
        result = runtime_rmsnorm_reference(x, g)
        np.testing.assert_array_equal(result.detach().numpy(), expected)
        result.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(g.grad).all())

    def test_swiglu_block_gradients(self):
        from experiments.t64_quality.t64cs_hybrid import SwiGLU
        ffn = SwiGLU(64, 128)
        x = torch.randn(2, 64, requires_grad=True)
        result = runtime_swiglu_block_reference(ffn, x)
        self.assertEqual(result.shape, x.shape)
        result.sum().backward()
        for p in (x, *ffn.parameters()):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_swiglu_matches_c_and_ste(self):
        rng = np.random.default_rng(1996)
        gate = rng.uniform(-100, 100, size=257).astype(np.float32)
        up = rng.normal(size=257).astype(np.float32)
        output = np.empty_like(gate)
        pf = ctypes.POINTER(ctypes.c_float)
        self.lib.t64_swiglu.argtypes = [pf, pf, ctypes.c_uint, pf]
        self.lib.t64_swiglu(gate.ctypes.data_as(pf), up.ctypes.data_as(pf), 257, output.ctypes.data_as(pf))
        g, u = torch.tensor(gate, requires_grad=True), torch.tensor(up, requires_grad=True)
        result = runtime_swiglu_reference(g, u)
        np.testing.assert_array_equal(result.detach().numpy(), output)
        result.sum().backward()
        self.assertTrue(torch.isfinite(g.grad).all() and torch.isfinite(u.grad).all())

    def test_kv_matches_c_and_ste(self):
        rng = np.random.default_rng(3); k = rng.normal(size=(2,64)).astype(np.float32); v = rng.normal(size=(2,64)).astype(np.float32)
        kc = (ctypes.c_int8 * (2*8*64))(); vc = (ctypes.c_int8 * (2*8*64))()
        ks = (ctypes.c_float * 16)(); vs = (ctypes.c_float * 16)()
        pf = ctypes.POINTER(ctypes.c_float)
        self.assertTrue(self.lib.t64_kv_store_ctx(k.ctypes.data_as(pf), v.ctypes.data_as(pf), 2,64,8,0,kc,ks,vc,vs))
        for xarr, bank, scales, planar in [(k,kc,ks,True),(v,vc,vs,False)]:
            x = torch.tensor(xarr, requires_grad=True); codes, scale = kv_int8(x)
            for h in range(2):
                offsets = [h*512 + (d*8 if planar else d) for d in range(64)]
                np.testing.assert_array_equal(codes[h].detach().numpy(), np.asarray(bank)[offsets])
                self.assertEqual(scale[h].item(), scales[h*8])
            ste_dequant(x,codes,scale).sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(x))

if __name__ == '__main__': unittest.main()
