import ctypes
from pathlib import Path
import random
import subprocess
import tempfile
import unittest
import torch
from codesign.numerics_v1 import qat_reference as ref

HERE = Path(__file__).resolve().parent
SAMPLER = HERE.parents[1] / 'benchmarks/n64/g3_champ16k_runtime_v1'


class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp')
        root = Path(cls.tmp.name)
        source = root / 'wrap.c'
        source.write_text('''#include "qat_candidate.h"
#include "t75_sampler.h"
int gate(const int16_t *x,size_t n,uint8_t *i,uint32_t *p) { return t64_gate_fixed(x,n,i,p); }
int attention(const int16_t *x,size_t n,uint32_t *p) { return t64_qat_attention(x,n,p); }
int rms(const int16_t *x,uint32_t e,int32_t *o) { return t64_qat_rms512(x,e,o); }
int sampler(const int32_t *q,const uint8_t *seen,unsigned n,unsigned *out) {
 t64_t75 s; if(!t64_t75_init(&s,n)) return 0;
 for(unsigned i=0;i<n;i++) if(seen[i] && !t64_t75_observe(&s,i)) return 0;
 return t64_t75_select(&s,q,n,out);
}
''')
        so = root/'ref.dylib'
        subprocess.run(['cc','-O2','-dynamiclib','-I',str(HERE),'-I',str(SAMPLER),str(source),str(SAMPLER/'t75_sampler.c'),'-o',str(so)],check=True)
        cls.lib = ctypes.CDLL(str(so))
        for fn in (cls.lib.gate,cls.lib.attention,cls.lib.rms,cls.lib.sampler): fn.restype=ctypes.c_int
        cls.lib.gate.argtypes=[ctypes.POINTER(ctypes.c_int16),ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint8),ctypes.POINTER(ctypes.c_uint32)]
        cls.lib.attention.argtypes=[ctypes.POINTER(ctypes.c_int16),ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint32)]
        cls.lib.rms.argtypes=[ctypes.POINTER(ctypes.c_int16),ctypes.c_uint32,ctypes.POINTER(ctypes.c_int32)]
        cls.lib.sampler.argtypes=[ctypes.POINTER(ctypes.c_int32),ctypes.POINTER(ctypes.c_uint8),ctypes.c_uint,ctypes.POINTER(ctypes.c_uint)]

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_random_and_boundary_bit_exact(self):
        rng=random.Random(1996)
        for iteration in range(100):
            n=rng.randint(1,255)
            values=[rng.randint(-32768,32767) for _ in range(n)] if iteration else [0]*n
            tensor=torch.tensor(values,dtype=torch.int16)
            x=(ctypes.c_int16*n)(*values); idx=ctypes.c_uint8(); prob=ctypes.c_uint32(); out=(ctypes.c_uint32*n)()
            self.assertTrue(self.lib.gate(x,n,ctypes.byref(idx),ctypes.byref(prob)))
            self.assertEqual((idx.value,prob.value),ref.router_gate(tensor))
            self.assertTrue(self.lib.attention(x,n,out))
            self.assertEqual(list(out),ref.attention_softmax(tensor).tolist())
            codes=[rng.randint(-2047,2047) for _ in range(512)] if iteration else [0]*512
            eps=rng.randint(0,2000000) if iteration else 0
            a=(ctypes.c_int16*512)(*codes); rms=(ctypes.c_int32*512)()
            self.assertTrue(self.lib.rms(a,eps,rms))
            self.assertEqual(list(rms),ref.rms512(torch.tensor(codes,dtype=torch.int16),eps).tolist())
            logits=[rng.randint(-2147483648,2147483647) for _ in range(n)] if iteration else [0]*n
            seen=[rng.randrange(2) for _ in range(n)]
            q=(ctypes.c_int32*n)(*logits); s=(ctypes.c_uint8*n)(*seen); winner=ctypes.c_uint()
            self.assertTrue(self.lib.sampler(q,s,n,ctypes.byref(winner)))
            self.assertEqual(winner.value,ref.sampler(torch.tensor(logits,dtype=torch.int32),torch.tensor(seen,dtype=torch.bool)))

    def test_extreme_accumulators_and_ties(self):
        for codes, eps in [([2047]*512, 0x7fffffff), ([-2047]*512, 0),
                           ([1]+[0]*511, 0), ([0]*512, 0x7fffffff)]:
            arr=(ctypes.c_int16*512)(*codes); out=(ctypes.c_int32*512)()
            self.assertTrue(self.lib.rms(arr,eps,out))
            self.assertEqual(list(out),ref.rms512(torch.tensor(codes,dtype=torch.int16),eps).tolist())
        for values in [[-32768,32767], [32767]*255, [-32768]*255, [0,0,-1]]:
            n=len(values); arr=(ctypes.c_int16*n)(*values); output=(ctypes.c_uint32*n)()
            self.assertTrue(self.lib.attention(arr,n,output))
            self.assertEqual(list(output),ref.attention_softmax(torch.tensor(values,dtype=torch.int16)).tolist())
        for values,seen in [([2147483647,2147483647],[1,1]), ([-2147483648,-2147483648],[0,1]), ([0,0],[0,1])]:
            n=len(values); q=(ctypes.c_int32*n)(*values); flags=(ctypes.c_uint8*n)(*seen); winner=ctypes.c_uint()
            self.assertTrue(self.lib.sampler(q,flags,n,ctypes.byref(winner)))
            self.assertEqual(winner.value,ref.sampler(torch.tensor(values,dtype=torch.int32),torch.tensor(seen,dtype=torch.bool)))

    def test_invalid(self):
        with self.assertRaises(ValueError): ref.router_gate(torch.tensor([],dtype=torch.int16))
        with self.assertRaises(ValueError): ref.rms512(torch.zeros(512,dtype=torch.int16),-1)
        with self.assertRaises(ValueError): ref.attention_softmax(torch.tensor([32768],dtype=torch.int32))

if __name__ == '__main__': unittest.main()
