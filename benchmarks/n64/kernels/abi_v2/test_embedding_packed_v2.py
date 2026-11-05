import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import unittest
import numpy as np

from benchmarks.n64.kernels.abi_v2 import embedding_packed_v2 as candidate
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as exporter


class PackedEmbedding(unittest.TestCase):
    def test_exported_rows_and_repeats(self):
        rng = np.random.default_rng(340)
        matrix = rng.uniform(-0.25, 0.25, (24, 128)).astype(np.float32)
        matrix[8:16, :64] = 0
        blob = exporter.pack_tiles_q15(matrix)
        expected = exporter.unpack_tiles_q15(blob, 24, 128).view(np.uint32)
        ids = [23, 0, 9, 9, 15, 16]
        self.assertEqual(candidate.lookup(blob, 24, 128, ids), expected[ids].tolist())
        state = {'embedding_blob': blob, 'embedding_rows': 24, 'embedding_cols': 128, 'input_ids': ids}
        result = candidate.input_embedding(state, None, None)
        self.assertEqual(result['hidden_bits'], expected[ids].tolist())
        result['hidden_bits'][0][0] ^= 1
        self.assertEqual(result['e0_bits'], expected[ids].tolist())

    def test_validation_of_touched_tiles(self):
        blob = exporter.pack_tiles_q15(np.zeros((16, 64), dtype=np.float32))
        bad = bytearray(blob)
        bad[2] = 0x89  # different row within the selected tile
        with self.assertRaises(ValueError):
            candidate.lookup(bytes(bad), 16, 64, [0])
        self.assertEqual(len(candidate.lookup(bytes(bad), 16, 64, [8])), 1)
        for ids in ([], [-1], [16], [True]):
            with self.assertRaises(ValueError):
                candidate.lookup(blob, 16, 64, ids)
        with self.assertRaises(ValueError):
            candidate.lookup(blob[:-1], 16, 64, [0])
        bad = bytearray(blob)
        bad[-4:-2] = b'\x80\x00'
        with self.assertRaises(ValueError):
            candidate.lookup(bytes(bad), 16, 64, [0])


if __name__ == '__main__':
    unittest.main()
