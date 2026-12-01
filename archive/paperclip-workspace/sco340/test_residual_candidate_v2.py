"""HOST synthetic comparison of residual candidate and source-shaped torch."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py')
SHA = 'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1'

class ResidualCandidate(unittest.TestCase):
    def test_order_and_failure_atomicity(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), SHA)
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / 'residual.dylib'
            subprocess.run(['cc', '-O2', '-fno-fast-math', '-ffp-contract=off',
                            '-dynamiclib', str(ROOT / 'residual_v2.c'), '-o', str(lib)], check=True)
            fn = ctypes.CDLL(str(lib)).residual_v2
            ptr = ctypes.POINTER(ctypes.c_float)
            fn.argtypes = [ptr, ptr, ptr, ptr, ptr, ctypes.c_size_t]
            fn.restype = ctypes.c_int
            rng = np.random.default_rng(340)
            x, shared, routed = [rng.standard_normal(257).astype(np.float32) for _ in range(3)]
            x[0], shared[0], routed[0] = 16777216., 1., -16777216.
            scratch, out = np.empty_like(x), np.full_like(x, -123.)
            args = [a.ctypes.data_as(ptr) for a in (x, shared, routed, scratch, out)]
            self.assertEqual(fn(*args, len(x)), 0)
            expected = (torch.from_numpy(x) + (torch.from_numpy(shared) + torch.from_numpy(routed))).numpy()
            np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
            self.assertEqual(out[0], 1.)
            routed[-1] = np.inf
            out.fill(-123.)
            self.assertEqual(fn(*args, len(x)), -1)
            self.assertTrue(np.all(out == -123.))
            routed[-1] = np.finfo(np.float32).max
            shared[-1] = np.finfo(np.float32).max
            self.assertEqual(fn(*args, len(x)), -1)
            self.assertTrue(np.all(out == -123.))
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), SHA)

if __name__ == '__main__':
    unittest.main()
