import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes, random, struct, subprocess, tempfile, unittest
from fractions import Fraction
from pathlib import Path
from benchmarks.n64.kernels.abi_v2.router_integer_candidate_v2 import gate, rne_div
HERE=Path(__file__).resolve().parent

def value(bits): return struct.unpack('>f', struct.pack('>I', bits))[0]

class InputParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=build.TemporaryDirectory()
        p=Path(cls.tmp.name)/'input.dylib'
        build.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-shared',str(HERE/'router_input_bits_v2.c'),'-o',str(p)],check=True)
        cls.f=ctypes.CDLL(str(p)).router_input_bits
        cls.f.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_uint32)]
        cls.f.restype=ctypes.c_int
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def check_case(self, bs):
        arr=(ctypes.c_uint32*len(bs))(*bs); out=(ctypes.c_uint32*len(bs))(); win=ctypes.c_size_t()
        self.assertEqual(self.f(arr,len(bs),ctypes.byref(win),out),0)
        xs=[value(b) for b in bs]; expected=max(range(len(xs)),key=xs.__getitem__)
        self.assertEqual(win.value,expected)
        m=Fraction.from_float(xs[expected]); ds=[]
        for x in xs:
            d=m-Fraction.from_float(x)
            ds.append(min(16<<24,rne_div(d.numerator<<24,d.denominator)))
        self.assertEqual(list(out),ds,bs)
    def test_exact(self):
        cases=[[0,0x80000000],[0x33000000,0x80000001],[0x7f7fffff,0xff7fffff],[0x41800000,0],[1,0x80000001],[0x3f800000,0x3f800001]]
        rng=random.Random(3402)
        for _ in range(10000):
            bs=[]
            for _ in range(rng.randrange(1,17)):
                b=rng.getrandbits(32)
                if (b>>23)&255==255: b &= ~(255<<23)
                bs.append(b)
            cases.append(bs)
        for bs in cases: self.check_case(bs)
    def test_failure_atomic(self):
        for bad in (0x7f800000,0xff800000,0x7fc00000):
            arr=(ctypes.c_uint32*2)(0,bad); out=(ctypes.c_uint32*2)(123,456); win=ctypes.c_size_t(77)
            self.assertEqual(self.f(arr,2,ctypes.byref(win),out),-1)
            self.assertEqual((win.value,list(out)),(77,[123,456]))
if __name__=='__main__': unittest.main()
