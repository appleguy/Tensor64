import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST: compare composed packed memory values to a scalar byte decoder."""
import ctypes as c
import pathlib
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as exporter
from benchmarks.n64.kernels.abi_v2.test_engram_checkpoint_address_v2 import engram_v2_indices

HERE = pathlib.Path(__file__).resolve().parent
U = c.c_uint32

class IndependentValues(unittest.TestCase):
    def test_varied_rows_and_chunking(self):
        with build.TemporaryDirectory() as td:
            lib = pathlib.Path(td) / 'values.dylib'
            names = ('engram_address_v2.c', 'engram_context_v2.c', 'engram_lookup_v2.c',
                     'engram_scale_v2.c', 'engram_values_v2.c', 'engram_multipliers_v2.c',
                     'engram_seeded_values_v2.c')
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-shared', *(str(HERE / n) for n in names), '-o', str(lib)], check=True)
            fn = c.CDLL(str(lib)).engram_seeded_values_v2
            p = c.POINTER
            fn.argtypes = [p(U), c.c_size_t, p(U), c.c_size_t, U, U, U, c.c_uint64, U,
                           p(c.c_uint8), c.c_size_t, p(U), p(c.c_int8), p(c.c_uint16),
                           p(c.c_float), p(c.c_float)]
            fn.restype = c.c_int
            rng = np.random.default_rng(34077)
            rows, vocab = 257, 16384
            raw = rng.normal(size=(rows, 64)).astype(np.float32)
            raw[0] = 0
            blob = exporter.pack_rows_int4_fp16(raw)
            table = (c.c_uint8 * len(blob)).from_buffer_copy(blob)
            tokens = rng.integers(0, vocab, size=41).tolist()
            left = [7, 16383]
            for oi, order in enumerate((2, 3)):
                expected_indices = engram_v2_indices(torch.tensor([tokens]), (2, 3), 4,
                    (rows, rows), vocab, torch.tensor([left]))[oi]
                for head in range(4):
                    for split in (0, 1, 17, len(tokens)):
                        history, chunk = left + tokens[:split], tokens[split:]
                        n = len(chunk)
                        hist = (U * len(history))(*history)
                        tok = (U * n)(*chunk)
                        idx = (U * n)(); codes = (c.c_int8 * (n * 64))()
                        scales = (c.c_uint16 * n)(); scratch = (c.c_float * (n * 64))()
                        out = (c.c_float * (n * 64))()
                        self.assertEqual(fn(hist, len(history), tok, n, order, vocab, head, 0,
                                            rows, table, len(blob), idx, codes, scales, scratch, out), 0)
                        self.assertEqual(list(idx), expected_indices[head][0, split:].tolist())
                        for i, index in enumerate(idx):
                            row = blob[index * 34:(index + 1) * 34]
                            scale = struct.unpack('>e', row[32:])[0]
                            for j in range(64):
                                code = ((row[j // 2] >> (4 * (j % 2))) & 15) - 8
                                expected = struct.pack('=f', code * scale)
                                self.assertEqual(struct.pack('=f', out[i * 64 + j]), expected)

                        if n:
                            out[0] = 123.0
                            self.assertNotEqual(fn(hist, len(history), tok, n, 1, vocab, head, 0,
                                                   rows, table, len(blob), idx, codes, scales, scratch, out), 0)
                            self.assertEqual(out[0], 123.0)

if __name__ == '__main__':
    unittest.main()
