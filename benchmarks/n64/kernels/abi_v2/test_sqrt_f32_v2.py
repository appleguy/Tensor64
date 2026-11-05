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

HERE = Path(__file__).resolve().parent

def reference(bits):
    x = struct.unpack('>f', bits.to_bytes(4, 'big'))[0]
    return int.from_bytes(struct.pack('>f', math.sqrt(x)), 'big')

class SqrtCandidate(unittest.TestCase):
    def test_bits(self):
        with build.TemporaryDirectory() as td:
            lib = Path(td) / 'sqrt.dylib'
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-dynamiclib', str(HERE / 'sqrt_f32_v2.c'), '-o', str(lib)], check=True)
            fn = C.CDLL(str(lib)).sco340_sqrt_f32_bits
            fn.argtypes = [C.c_uint32, C.POINTER(C.c_uint32)]
            fn.restype = C.c_int
            rng = random.Random(340)
            samples = [rng.randrange(0x7f800000) for _ in range(100000)]
            samples += [0, 1, 2, 0x007fffff, 0x00800000, 0x3f800000, 0x40000000, 0x7f7fffff]
            for bits in samples:
                out = C.c_uint32(0xdeadbeef)
                self.assertEqual(fn(bits, C.byref(out)), 0)
                self.assertEqual(out.value, reference(bits), hex(bits))
            out = C.c_uint32(1)
            self.assertEqual(fn(0x80000000, C.byref(out)), 0)
            self.assertEqual(out.value, 0x80000000)
            for bits in (0xbf800000, 0x80000001, 0x7f800000, 0xff800000, 0x7fc00000):
                out.value = 0xdeadbeef
                self.assertEqual(fn(bits, C.byref(out)), -1)
                self.assertEqual(out.value, 0xdeadbeef)
            self.assertEqual(fn(0, None), -1)

if __name__ == '__main__': unittest.main()
