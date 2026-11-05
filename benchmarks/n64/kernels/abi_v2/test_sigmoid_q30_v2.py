import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes as C
import math
import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from benchmarks.n64.kernels.abi_v2.router_integer_candidate_v2 import gate, Q

HERE = Path(__file__).resolve().parent

def bits(x): return struct.unpack('>I', struct.pack('>f', x))[0]
def value(b): return struct.unpack('>f', struct.pack('>I', b))[0]

class Sigmoid(unittest.TestCase):
    def test_candidate(self):
        with build.TemporaryDirectory() as td:
            lib = Path(td)/'s.dylib'
            build.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-dynamiclib',
                *(str(HERE/p) for p in ('sigmoid_q30_v2.c','router_input_bits_v2.c','router_q30_core_v2.c')),
                '-o',str(lib)],check=True)
            fn=C.CDLL(str(lib)).sigmoid_q30_bits
            fn.argtypes=[C.c_uint32,C.POINTER(C.c_uint32)]; fn.restype=C.c_int
            rng=random.Random(340)
            samples=[0,0x80000000,0x7f7fffff,0xff7fffff,0x41800000,0xc1800000,
                     1,0x80000001,0x3f800000,0xbf800000]
            samples += [bits(rng.uniform(-20,20)) for _ in range(10000)]
            maxerr=0.0
            for b in samples:
                z=value(b); out=C.c_uint32(0xdeadbeef)
                self.assertEqual(fn(b,C.byref(out)),0)
                w,q=gate([0.0,z]); expected=q if w==1 else Q-q
                self.assertEqual(out.value,bits(expected/Q),hex(b))
                ref=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
                maxerr=max(maxerr,abs(value(out.value)-ref))
            self.assertLess(maxerr,0.0004)
            for b in (0x7f800000,0xff800000,0x7fc00000):
                out=C.c_uint32(0xdeadbeef)
                self.assertEqual(fn(b,C.byref(out)),-1)
                self.assertEqual(out.value,0xdeadbeef)
            self.assertEqual(fn(0,None),-1)
            print('sample max absolute error:',maxerr)

if __name__=='__main__': unittest.main()
