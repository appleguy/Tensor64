import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST / UNCLEAN: check eight-table concatenation against independent decoding."""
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
P = c.POINTER

class ConcatTest(unittest.TestCase):
    def test_order_and_error_atomicity(self):
        with build.TemporaryDirectory() as td:
            lib = pathlib.Path(td) / 'concat.dylib'
            names = ('engram_address_v2.c', 'engram_context_v2.c', 'engram_lookup_v2.c',
                     'engram_scale_v2.c', 'engram_values_v2.c', 'engram_multipliers_v2.c',
                     'engram_seeded_values_v2.c', 'engram_concat_v2.c')
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-shared',
                            *(str(HERE / n) for n in names), '-o', str(lib)], check=True)
            fn = c.CDLL(str(lib)).engram_concat_v2
            fn.argtypes = [P(U), c.c_size_t, P(U), c.c_size_t, U, c.c_uint64, P(U),
                           P(P(c.c_uint8)), P(c.c_size_t), P(U), P(c.c_int8), P(c.c_uint16),
                           P(c.c_float), P(c.c_float), P(c.c_float), P(c.c_float)]
            fn.restype = c.c_int
            rng = np.random.default_rng(34078)
            rows = (17, 23); vocab = 16384; n = 13
            blobs = [exporter.pack_rows_int4_fp16(rng.normal(i, 1, (rows[i // 4], 64)).astype(np.float32)) for i in range(8)]
            arrays = [(c.c_uint8 * len(b)).from_buffer_copy(b) for b in blobs]
            tables = (P(c.c_uint8) * 8)(*(c.cast(a, P(c.c_uint8)) for a in arrays))
            lengths = (c.c_size_t * 8)(*(len(b) for b in blobs))
            row_counts = (U * 2)(*rows)
            left = [12, 55]; tokens = rng.integers(0, vocab, size=n).tolist()
            lhs = (U * len(left))(*left); ts = (U * n)(*tokens)
            idx = (U * n)(); codes = (c.c_int8 * (n * 64))(); scales = (c.c_uint16 * n)()
            tmp = (c.c_float * (n * 64))(); vals = (c.c_float * (n * 64))()
            stage = (c.c_float * (n * 512))(); out = (c.c_float * (n * 512))()
            args = (lhs, len(left), ts, n, vocab, 0, row_counts, tables, lengths, idx, codes, scales, tmp, vals, stage, out)
            self.assertEqual(fn(*args), 0)
            indices = engram_v2_indices(torch.tensor([tokens]), (2, 3), 4, rows, vocab, torch.tensor([left]))
            for o in range(2):
                for h in range(4):
                    blob = blobs[o * 4 + h]
                    for i, index in enumerate(indices[o][h][0].tolist()):
                        row = blob[index * 34:(index + 1) * 34]
                        scale = struct.unpack('>e', row[32:])[0]
                        for j in range(64):
                            code = ((row[j // 2] >> (4 * (j % 2))) & 15) - 8
                            self.assertEqual(struct.pack('=f', out[i * 512 + (o * 4 + h) * 64 + j]), struct.pack('=f', code * scale))
            out[:] = [123.0] * len(out)
            lengths[7] -= 1
            self.assertNotEqual(fn(*args), 0)
            self.assertTrue(all(v == 123.0 for v in out))

if __name__ == '__main__':
    unittest.main()
