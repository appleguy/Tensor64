"""HOST: causal chunk assembly compared with the pinned training hasher."""
import ctypes
import hashlib
import pathlib
import random
import subprocess
import tempfile
import unittest

import torch
from test_engram_checkpoint_address_v2 import MODEL, hash_multipliers, engram_v2_indices

HERE = pathlib.Path(__file__).resolve().parent
U32 = ctypes.c_uint32


class ContextCandidate(unittest.TestCase):
    def test_context_and_chunk_equivalence(self):
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                         '74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced')
        with tempfile.TemporaryDirectory() as td:
            lib = pathlib.Path(td) / 'context.dylib'
            subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-shared', str(HERE / 'engram_address_v2.c'),
                            str(HERE / 'engram_context_v2.c'), '-o', str(lib)], check=True)
            fn = ctypes.CDLL(str(lib)).engram_context_v2
            ptr = ctypes.POINTER(U32)
            fn.argtypes = [ptr, ctypes.c_size_t, ptr, ctypes.c_size_t, ctypes.c_size_t,
                           U32, ptr, U32, ptr]
            fn.restype = ctypes.c_int
            rng = random.Random(34001)
            for left in ([], [16383], [0, 8192], [9, 7, 1, 16383]):
                tokens = [0, 16383] + [rng.randrange(16384) for _ in range(61)]
                ref = engram_v2_indices(torch.tensor([tokens]), (2, 3), 4,
                                        (1179649, 1966123), 16384,
                                        torch.tensor([left]) if left else None)
                for oi, order in enumerate((2, 3)):
                    for head in range(4):
                        mult = (U32 * (order + 1))(*hash_multipliers(order, head, 0))
                        def run(prefix, seq):
                            out = (U32 * len(seq))(*([0xdeadbeef] * len(seq)))
                            la = (U32 * len(prefix))(*prefix) if prefix else None
                            ta = (U32 * len(seq))(*seq) if seq else None
                            rc = fn(la, len(prefix), ta, len(seq), order, 16384, mult,
                                    (1179649, 1966123)[oi], out)
                            self.assertEqual(rc, 0)
                            return list(out)
                        expected = ref[oi][head][0].tolist()
                        self.assertEqual(run(left, tokens), expected)
                        for split in (0, 1, 2, 31, len(tokens)):
                            self.assertEqual(run(left, tokens[:split]) +
                                             run(left + tokens[:split], tokens[split:]), expected)
                        out = (U32 * 2)(0xdeadbeef, 0xdeadbeef)
                        bad = (U32 * 2)(1, 16384)
                        self.assertEqual(fn(None, 0, bad, 2, order, 16384, mult,
                                            (1179649, 1966123)[oi], out), -1)
                        self.assertEqual(list(out), [0xdeadbeef, 0xdeadbeef])


if __name__ == '__main__':
    unittest.main()
