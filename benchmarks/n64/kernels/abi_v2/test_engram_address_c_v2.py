import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Synthetic host comparison of checkpoint addressing, including left context."""
import ctypes
import hashlib
import pathlib
import random
import subprocess
import tempfile
import unittest

import torch
from benchmarks.n64.kernels.abi_v2.test_engram_checkpoint_address_v2 import hash_multipliers, engram_v2_indices

HERE = pathlib.Path(__file__).resolve().parent


class AddressCandidate(unittest.TestCase):
    def test_against_tensor_hasher(self):
        with build.TemporaryDirectory() as td:
            libpath = pathlib.Path(td) / 'hash.dylib'
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-shared', str(HERE / 'engram_address_v2.c'), '-o', str(libpath)], check=True)
            fn = ctypes.CDLL(str(libpath)).engram_address_v2
            ptr = ctypes.POINTER(ctypes.c_uint32)
            fn.argtypes = [ptr, ctypes.c_size_t, ptr, ctypes.c_uint32, ptr]
            fn.restype = ctypes.c_int
            rng = random.Random(340)
            checks = 0
            for left in ([], [0], [16383, 8192], [6, 7, 8, 9]):
                tokens = [0, 16383] + [rng.randrange(16384) for _ in range(126)]
                ctx = torch.tensor([left], dtype=torch.long) if left else None
                ref = engram_v2_indices(torch.tensor([tokens]), (2, 3), 4,
                                        (1179649, 1966123), 16384, ctx)
                prefix = ([16384] * max(0, 2 - len(left)) + left)[-2:]
                for oi, order in enumerate((2, 3)):
                    for head in range(4):
                        mult = (ctypes.c_uint32 * (order + 1))(*hash_multipliers(order, head, 0))
                        for pos in range(len(tokens)):
                            window = (prefix + tokens)[2 + pos - order + 1:3 + pos]
                            arr = (ctypes.c_uint32 * order)(*window)
                            out = ctypes.c_uint32(0xdeadbeef)
                            self.assertEqual(fn(arr, order, mult, (1179649, 1966123)[oi], ctypes.byref(out)), 0)
                            self.assertEqual(out.value, ref[oi][head][0, pos].item())
                            checks += 1
            self.assertEqual(checks, 4096)
            out = ctypes.c_uint32(0xdeadbeef)
            self.assertEqual(fn(None, 2, None, 1, ctypes.byref(out)), -1)
            self.assertEqual(out.value, 0xdeadbeef)


if __name__ == '__main__':
    unittest.main()
