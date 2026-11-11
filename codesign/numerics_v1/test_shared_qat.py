import ctypes
from pathlib import Path
import random
import subprocess
import tempfile
import unittest
import numpy as np
import torch
from codesign.numerics_v1 import shared_qat as qat

ROOT=Path(__file__).resolve().parents[2]
KERNELS=ROOT/'benchmarks/n64/kernels'
P16=ctypes.POINTER(ctypes.c_int16); P32=ctypes.POINTER(ctypes.c_int32)
PF=ctypes.POINTER(ctypes.c_float); P8=ctypes.POINTER(ctypes.c_int8); PU8=ctypes.POINTER(ctypes.c_uint8)
def ptr(x,t): return x.ctypes.data_as(t)


def pack(codes,scales):
    rows,cols=codes.shape; groups=(cols+63)//64
    out=bytearray(rows*cols//2)
    for r in range(rows):
        for c in range(cols):
            tile=(c//64)*(rows//8)+r//8
            offset=tile*256+((c%64)//4)*16+(r%8)*2
            if cols%64 and c//64==cols//64:
                offset=(cols//64)*(rows//8)*256+(r//8)*((cols%64)*4)+((c%64)//4)*16+(r%8)*2
            word=(out[offset]<<8)|out[offset+1]
            word |= (int(codes[r,c])+8) << (4*(c%4))
            out[offset]=word>>8; out[offset+1]=word&255
    sc=bytearray()
    for g in range(groups):
        for r8 in range(rows//8): sc.extend(int(scales[r8,g]).to_bytes(2,'big'))
    return np.frombuffer(out,dtype=np.uint8).copy(),np.frombuffer(sc,dtype=np.uint8).copy()


class SharedQATTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp')
        root=Path(cls.tmp.name); source=root/'wrap.c'; lib=root/'q.dylib'
        source.write_text('''#include "t64_kernels.h"
int qa(float*x,unsigned n,int16_t*a,int32_t*s,float*scale){t64_quant q={a,s,0,n};int ok=t64_quantize_act(x,n,&q);*scale=q.scale;return ok;}
int kv(float*k,float*v,unsigned h,unsigned d,unsigned c,unsigned p,int8_t*kc,float*ks,int8_t*vc,float*vs){return t64_kv_store_ctx(k,v,h,d,c,p,kc,ks,vc,vs);}
int gv(unsigned r,unsigned c,const uint8_t*w,const uint8_t*s,int16_t*a,int32_t*o){t64_mat m={r,c,w,s};t64_quant q={a,0,1,c};return t64_gemv_i4_q6(&m,&q,o);}
int ep(int32_t q,float s,float*out){return t64_q6_epilogue(q,s,out);}
''')
        subprocess.run(['cc','-O2','-ffp-contract=off','-dynamiclib','-I',str(KERNELS),str(source),str(KERNELS/'norm_quant.c'),str(KERNELS/'kv_store.c'),str(KERNELS/'gemv_i4.c'),'-lm','-o',str(lib)],check=True)
        cls.lib=ctypes.CDLL(str(lib))
        cls.lib.qa.argtypes=[PF,ctypes.c_uint,P16,P32,PF];cls.lib.qa.restype=ctypes.c_int
        cls.lib.kv.argtypes=[PF,PF,ctypes.c_uint,ctypes.c_uint,ctypes.c_uint,ctypes.c_uint,P8,PF,P8,PF];cls.lib.kv.restype=ctypes.c_int
        cls.lib.gv.argtypes=[ctypes.c_uint,ctypes.c_uint,PU8,PU8,P16,P32];cls.lib.gv.restype=ctypes.c_int
        cls.lib.ep.argtypes=[ctypes.c_int32,ctypes.c_float,PF];cls.lib.ep.restype=ctypes.c_int
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_activation_bit_exact_including_padding(self):
        rng=np.random.default_rng(1996)
        cases=[np.zeros(n,dtype=np.float32) for n in (1,63,64,65,672,4096)]
        cases += [(rng.normal(size=n)*10**rng.uniform(-6,4)).astype(np.float32) for n in [1,4,63,64,65,128,512,672,1024]*15]
        cases += [np.array([1.,-1.,0.,np.nextafter(np.float32(0),np.float32(1))],dtype=np.float32), np.array([8191.,-8191.,.5,1.5,2.5,-.5,-1.5,-2.5],dtype=np.float32)]
        for x in cases:
            groups=(len(x)+63)//64; out=np.full(groups*64,123,dtype=np.int16); sums=np.full(groups,999,dtype=np.int32); scale=np.zeros(1,dtype=np.float32)
            self.assertTrue(self.lib.qa(ptr(x,PF),len(x),ptr(out,P16),ptr(sums,P32),ptr(scale,PF)))
            q,s,sc=qat.quantize_act(torch.from_numpy(x))
            self.assertTrue(np.array_equal(out,q.numpy()));self.assertTrue(np.array_equal(sums,s.numpy()))
            self.assertEqual(int(scale.view(np.uint32)[0]),int(sc.numpy().view(np.uint32)))
        for value in (float('nan'),float('inf')):
            with self.assertRaises(ValueError): qat.quantize_act(torch.tensor([value]))

    def test_kv_bits_and_layout(self):
        rng=np.random.default_rng(42); heads,dim,ctx=2,64,24
        for step in range(60):
            pos=(0,7,8,15,16,23)[step%6]
            k=(rng.normal(size=(heads,dim))*10**rng.uniform(-7,3)).astype(np.float32)
            v=(rng.normal(size=(heads,dim))*10**rng.uniform(-7,3)).astype(np.float32)
            if step==0: k.fill(0);v.fill(0)
            if step==1:
                k.fill(0);v.fill(0)
                k[:,0:8]=np.array([127,-127,.5,1.5,2.5,-.5,-1.5,-2.5],dtype=np.float32)
                v[:,:8]=k[:,:8]
            kc=rng.integers(-127,128,(heads,ctx//8,dim,8),dtype=np.int8);vc=rng.integers(-127,128,(heads,ctx,dim),dtype=np.int8)
            ks=rng.normal(size=(heads,ctx)).astype(np.float32);vs=rng.normal(size=(heads,ctx)).astype(np.float32)
            expected=qat.kv_store(torch.from_numpy(k),torch.from_numpy(v),ctx,pos,*[torch.from_numpy(z) for z in (kc,ks,vc,vs)])
            self.assertTrue(self.lib.kv(ptr(k,PF),ptr(v,PF),heads,dim,ctx,pos,ptr(kc,P8),ptr(ks,PF),ptr(vc,P8),ptr(vs,PF)))
            for actual,want in zip((kc,ks,vc,vs),expected):
                self.assertTrue(np.array_equal(actual.view(np.uint8),want.numpy().view(np.uint8)))
        with self.assertRaises(ValueError): qat.kv_quantize(torch.tensor([[float('nan')]]))

    def test_batched_adapter_matches_row_reference_edge_cases(self):
        torch.manual_seed(22)
        for cols in (4, 60, 64, 68, 132):
            w = torch.randn(16, cols) * 0.13
            x = torch.randn(9, cols)
            x[0].zero_()
            x[1].fill_(1e-9)
            x[2].fill_(-3.0)
            codes, scales = qat.encode_weight_q15(w)
            expected = torch.stack([qat.linear_ste(row, w, codes, scales) for row in x])
            actual = qat.linear_ste_from_weight(x, w)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

    def test_weight_encoding_and_batched_training_adapter(self):
        torch.manual_seed(1996)
        for cols in (64,68,128):
            weight=torch.randn(16,cols,requires_grad=True)*0.1
            weight.retain_grad()
            x=torch.randn(2,3,cols,requires_grad=True)
            codes,scales=qat.encode_weight_q15(weight)
            packed,scale_bytes=pack(codes.numpy(),scales.numpy())
            y=qat.linear_ste_from_weight(x,weight)
            for i,row in enumerate(x.detach().reshape(-1,cols)):
                q,_,sc=qat.quantize_act(row)
                out=np.zeros(16,dtype=np.int32)
                self.assertTrue(self.lib.gv(16,cols,ptr(packed,PU8),ptr(scale_bytes,PU8),ptr(q.numpy(),P16),ptr(out,P32)))
                expected=np.zeros(16,dtype=np.float32)
                for j,val in enumerate(out):
                    result=ctypes.c_float()
                    self.assertTrue(self.lib.ep(int(val),float(sc),ctypes.byref(result)))
                    expected[j]=result.value
                self.assertTrue(np.array_equal(y.detach().reshape(-1,16)[i].numpy().view(np.uint32),expected.view(np.uint32)))
            y.sum().backward()
            expected_x=weight.detach().sum(0).expand_as(x)
            torch.testing.assert_close(x.grad,expected_x)
            torch.testing.assert_close(weight.grad,x.detach().reshape(-1,cols).sum(0).expand_as(weight))

    def test_q6_tiles_epilogue_and_training_gradients(self):
        rng=np.random.default_rng(77)
        for cols in (4,64,68,128,132,512,672):
            rows=16; groups=(cols+63)//64
            for _ in range(8):
                codes=rng.integers(-8,8,(rows,cols),dtype=np.int8); scales=rng.integers(0,32768,(rows//8,groups),dtype=np.int32)
                act=rng.integers(-8191,8192,groups*64,dtype=np.int16)
                packed,packed_scale=pack(codes,scales); out=np.zeros(rows,dtype=np.int32)
                self.assertTrue(self.lib.gv(rows,cols,ptr(packed,PU8),ptr(packed_scale,PU8),ptr(act,P16),ptr(out,P32)))
                got=qat.gemv_q6(torch.from_numpy(codes),torch.from_numpy(scales),torch.from_numpy(act),cols)
                self.assertTrue(np.array_equal(out,got.numpy()))
                scale=np.float32(0.00234567); expected=qat.q6_epilogue(got,torch.tensor(scale)).numpy()
                for q,y in zip(out,expected):
                    val=ctypes.c_float();self.assertTrue(self.lib.ep(int(q),float(scale),ctypes.byref(val)))
                    self.assertEqual(np.float32(val.value).view(np.uint32),y.view(np.uint32))
        x=torch.randn(64,requires_grad=True);w=torch.randn(8,64,requires_grad=True)
        codes=torch.randint(-8,8,(8,64),dtype=torch.int8);scales=torch.tensor([[1234]],dtype=torch.int32)
        y=qat.linear_ste(x,w,codes,scales);q,_,s=qat.quantize_act(x.detach())
        self.assertTrue(torch.equal(y.detach(),qat.q6_epilogue(qat.gemv_q6(codes,scales,q,64),s)))
        y.sum().backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertTrue(torch.isfinite(w.grad).all())
        kv=torch.randn(2,64,requires_grad=True);qat.kv_ste(kv).sum().backward();self.assertTrue(torch.equal(kv.grad,torch.ones_like(kv)))

if __name__=='__main__':unittest.main()
