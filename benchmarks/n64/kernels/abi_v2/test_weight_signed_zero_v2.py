"""Packed integer zero collapses the sign of a tiny negative weight."""
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as ex


class WeightSignedZero(unittest.TestCase):
    def test_original_fixture(self):
        w = np.zeros((8, 64), dtype=np.float32)
        w[0, 0], w[0, 1] = .07, -.001
        scale = ex.tile_scales_f32(w, 4)[0, 0]
        control = np.clip(np.round(w / scale), -8, 7) * scale
        decoded = ex.unpack_tiles(ex.pack_tiles(w, scale_format='q15'), 8, 64, 'q15')
        self.assertTrue(np.signbit(control[0, 1]))
        self.assertEqual(decoded[0, 1], 0)
        self.assertFalse(np.signbit(decoded[0, 1]))
