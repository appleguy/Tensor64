import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes
import pathlib
import subprocess
import tempfile
import unittest

import numpy as np
from benchmarks.n64.kernels.abi_v2 import embedding_packed_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as exporter


class PackedC(unittest.TestCase):
    def test_separate_c_reader_and_late_error(self):
        with build.TemporaryDirectory() as tmp:
            lib = pathlib.Path(tmp) / 'reader.dylib'
            build.run(['cc', '-std=c11', '-O2', '-dynamiclib',
                            str(pathlib.Path(__file__).with_name('embedding_packed_v2.c')),
                            '-o', str(lib)], check=True)
            fn = ctypes.CDLL(str(lib)).embedding_packed_v2
            u8 = ctypes.c_uint8
            u32 = ctypes.c_uint32
            fn.argtypes = [ctypes.POINTER(u8), ctypes.c_size_t, ctypes.c_size_t,
                           ctypes.c_size_t, ctypes.POINTER(u32), ctypes.c_size_t,
                           ctypes.POINTER(u32)]
            rng = np.random.default_rng(34017)
            for rows, cols in [(8, 64), (24, 128), (32, 192)]:
                for _ in range(12):
                    matrix = rng.uniform(-1, 1, (rows, cols)).astype(np.float32)
                    blob = exporter.pack_tiles_q15(matrix)
                    ids = [rows - 1, 0, rows // 2, rows - 1]
                    b = (u8 * len(blob)).from_buffer_copy(blob)
                    idx = (u32 * len(ids))(*ids)
                    out = (u32 * (len(ids) * cols))()
                    self.assertEqual(fn(b, len(blob), rows, cols, idx, len(ids), out), 0)
                    self.assertEqual(list(out), sum(scalar.lookup(blob, rows, cols, ids), []))
                    idx[-1] = rows
                    for i in range(len(out)): out[i] = 0xdeadbeef
                    self.assertEqual(fn(b, len(blob), rows, cols, idx, len(ids), out), -1)
                    self.assertTrue(all(x == 0xdeadbeef for x in out))
            blob = bytearray(exporter.pack_tiles_q15(np.zeros((16, 64), dtype=np.float32)))
            blob[256] = 0x89
            b = (u8 * len(blob)).from_buffer_copy(blob)
            idx = (u32 * 2)(0, 8)
            out = (u32 * 128)(*([0xdeadbeef] * 128))
            self.assertEqual(fn(b, len(blob), 16, 64, idx, 2, out), -1)
            self.assertTrue(all(x == 0xdeadbeef for x in out))


if __name__ == '__main__':
    unittest.main()
