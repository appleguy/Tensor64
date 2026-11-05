import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST negative controls for the existing Q6-to-float epilogue."""
import ctypes as C
import hashlib
import pathlib
import subprocess
import tempfile
import unittest

import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

SRC = k.ROOT / 'benchmarks/n64/kernels/gemv_i4.c'


class EpilogueBoundary(unittest.TestCase):
    def test_subnormal_scale_order(self):
        before = hashlib.sha256(SRC.read_bytes()).hexdigest()
        with build.TemporaryDirectory() as tmp:
            lib = pathlib.Path(tmp) / 'epilogue.dylib'
            build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off',
                            '-fno-fast-math', '-shared', '-fPIC', '-I', str(SRC.parent),
                            str(SRC), '-o', str(lib)], check=True)
            fn = C.CDLL(str(lib)).t64_q6_epilogue
            fn.argtypes = [C.c_int32, C.c_float, C.POINTER(C.c_float)]
            fn.restype = C.c_bool
            out = C.c_float(9)
            tiny = np.nextafter(np.float32(0), np.float32(1))
            self.assertTrue(fn(64, float(tiny), C.byref(out)))
            self.assertEqual(out.value, 0.0)
            # Multiplication first would retain this value; it is not the
            # ordering specified by the source being tested.
            self.assertEqual(np.float32(np.float32(64) * tiny / np.float32(64)), tiny)
        self.assertEqual(before, hashlib.sha256(SRC.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
