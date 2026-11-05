import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST exhaustive half-scale decoding, not target or full graph proof."""
import ctypes
import pathlib
import subprocess
import tempfile
import unittest
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

class EngramScale(unittest.TestCase):
    def test_all_half_encodings(self):
        with build.TemporaryDirectory() as td:
            lib = pathlib.Path(td) / 'scale.dylib'
            build.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared',
                            str(HERE/'engram_scale_v2.c'),'-o',str(lib)], check=True)
            fn = ctypes.CDLL(str(lib)).engram_scale_v2
            fn.argtypes = [ctypes.POINTER(ctypes.c_int8),ctypes.c_uint16,ctypes.POINTER(ctypes.c_float)]
            fn.restype = ctypes.c_int
            codes = np.tile(np.arange(-8,8,dtype=np.int8),4)
            zeros = np.zeros(64,dtype=np.int8)
            out = np.empty(64,dtype=np.float32)
            for h in range(65536):
                exp, frac, sign = (h >> 10) & 31, h & 1023, h >> 15
                c = zeros if not (exp or frac) else codes
                out.fill(123.0)
                result = fn(c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),h,
                            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
                valid = exp != 31 and not (sign and (exp or frac))
                if not valid:
                    self.assertEqual(result,-1,hex(h))
                    self.assertTrue(np.all(out == 123.0),hex(h))
                    continue
                self.assertEqual(result,0,hex(h))
                scale = np.array([h],dtype=np.uint16).view(np.float16).astype(np.float32)[0]
                expected = c.astype(np.float32) * scale
                np.testing.assert_array_equal(out.view(np.uint32),expected.view(np.uint32),err_msg=hex(h))
            bad = codes.copy(); bad[63] = 8; out.fill(123)
            self.assertEqual(fn(bad.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),0x3c00,
                                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),-1)
            self.assertTrue(np.all(out == 123))
            self.assertEqual(fn(codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),0,
                                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),-1)
            self.assertTrue(np.all(out == 123))

if __name__ == '__main__': unittest.main()
