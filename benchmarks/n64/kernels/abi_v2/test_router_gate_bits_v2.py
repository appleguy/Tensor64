import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes, random, struct, subprocess, tempfile, unittest
from pathlib import Path
from benchmarks.n64.kernels.abi_v2.router_integer_candidate_v2 import gate
from benchmarks.n64.kernels.abi_v2.test_router_input_bits_v2 import value
HERE=Path(__file__).resolve().parent
class GateParity(unittest.TestCase):
    def test_composed(self):
        with build.TemporaryDirectory() as t:
            lib=Path(t)/'gate.dylib'
            build.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-shared',*[str(HERE/p) for p in ('router_input_bits_v2.c','router_q30_core_v2.c','router_gate_bits_v2.c')],'-o',str(lib)],check=True)
            f=ctypes.CDLL(str(lib)).router_gate_bits
            f.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_uint32)]
            f.restype=ctypes.c_int
            rng=random.Random(3403)
            cases=[[0,0x80000000],[0x33000000,0x80000001],[0,0xc036a384,0xbe4b3300],[0]*16]
            for _ in range(5000):
                # Mix neighboring finite values with arbitrary binary32 values.
                b=rng.randrange(0x30000000,0x41000000)
                cases.append([b+rng.randrange(-100000,100000) for _ in range(rng.randrange(1,17))])
            for bs in cases:
                arr=(ctypes.c_uint32*len(bs))(*bs); w=ctypes.c_size_t(99); out=ctypes.c_uint32(123)
                self.assertEqual(f(arr,len(bs),ctypes.byref(w),ctypes.byref(out)),0)
                ew,q=gate([value(b) for b in bs])
                expected=struct.unpack('>I',struct.pack('>f',q/(1<<30)))[0]
                self.assertEqual((w.value,out.value),(ew,expected))
            arr=(ctypes.c_uint32*2)(0,0x7fc00000); w=ctypes.c_size_t(99); out=ctypes.c_uint32(123)
            self.assertEqual(f(arr,2,ctypes.byref(w),ctypes.byref(out)),-1)
            self.assertEqual((w.value,out.value),(99,123))
if __name__=='__main__': unittest.main()
