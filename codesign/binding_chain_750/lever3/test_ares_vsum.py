"""Independent headless Ares RSP vs Python signed-int32 oracle tests.
The real T75 corpus is exercised by run_ares_vsum.py, not this synthetic gate.
"""
import ctypes as C
from pathlib import Path
import random
import unittest

HERE=Path(__file__).resolve().parent

class AresVSum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=HERE/"libares_vsum.dylib"
        if not p.exists(): raise unittest.SkipTest("build_ares_vsum.py first")
        cls.lib=C.CDLL(str(p))
        cls.f=cls.lib.t64_vsum_ares
        cls.f.argtypes=[C.c_void_p,C.c_uint,C.c_void_p,C.c_uint,C.c_uint,
                        C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p]
        cls.f.restype=C.c_int
        cls.code=(HERE/"shadow/vsum-imem.bin").read_bytes()
        cls.state=(HERE/"shadow/vsum-dmem.bin").read_bytes()
        assert len(cls.code)==2336 and len(cls.state)==3632

    def run_case(self,seed):
        rng=random.Random(seed)
        v=[rng.randint(-128,127) for _ in range(256*64)]
        w=[rng.randint(0,32767) for _ in range(256)]
        if seed==0:w=[0]*256
        if seed==1:v=[-128]*(256*64);w=[32767]*256
        if seed==2:v=[127]*(256*64);w=[32767]*256
        V=(C.c_int8*len(v))(*v);W=(C.c_int16*len(w))(*w)
        out=(C.c_int32*64)();steps=C.c_uint();dma=C.c_uint()
        rc=self.f(C.c_char_p(self.code),len(self.code),C.c_char_p(self.state),
                  len(self.state),0x6dc,V,W,out,C.byref(steps),C.byref(dma))
        self.assertEqual(rc,0)
        self.assertEqual(dma.value,18)
        self.assertEqual(steps.value,8937)
        for d in range(64):
            expected=sum(v[t*64+d]*w[t] for t in range(256))
            self.assertEqual(out[d],expected,(seed,d))
    def test_exact_edges_and_random(self):
        for seed in range(12):
            with self.subTest(seed=seed):self.run_case(seed)

if __name__=="__main__":unittest.main()
