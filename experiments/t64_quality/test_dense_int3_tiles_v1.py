"""Pure-standard-library contract tests for dense_int3_tiles_v1."""
from __future__ import annotations

import random
import struct
import unittest

from experiments.t64_quality.dense_int3_tiles_v1 import (
    FORMAT_ID,
    TILE_CODE_BYTES,
    pack_dense_int3_tiles_v1,
    packed_size,
    pack_weights_dense_int3_v1,
    unpack_dense_int3_tiles_v1,
)


class DenseInt3TileContractTests(unittest.TestCase):
    def test_export_adapter_matches_existing_nibble_int3_values(self):
        import numpy as np
        from experiments.t64_quality.export_tile_bits_v1 import pack_tiles_f16, unpack_tiles_f16
        weights = np.random.default_rng(64).normal(size=(16, 128)).astype(np.float32)
        weights[7, 63] = 9.25
        dense = pack_weights_dense_int3_v1(weights)
        codes, scales = unpack_dense_int3_tiles_v1(dense, 16, 128)
        actual = np.empty_like(weights)
        for r in range(16):
            for c in range(128):
                actual[r, c] = np.float32(codes[r][c]) * np.float32(scales[r // 8][c // 64])
        expected = unpack_tiles_f16(pack_tiles_f16(weights, 3), 16, 128)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        self.assertEqual(len(dense), 4 * 194)
        self.assertEqual(len(pack_tiles_f16(weights, 3)), 4 * 258)

    def test_rsp_lpv_vmudl_decode_contract(self):
        # Independent instruction-semantics model for the assembled prototype:
        # LPV -> byte<<8; VMUDL -> unsigned product high half; VAND -> bit0.
        rng = random.Random(64)
        codes = [[rng.randrange(-4, 4) for _ in range(64)] for _ in range(8)]
        blob = pack_dense_int3_tiles_v1(codes, [[0.5]])
        for group in range(8):
            for col in range(8):
                for row in range(8):
                    bits = []
                    for plane in range(3):
                        vector_lane = blob[group * 24 + plane * 8 + row] << 8
                        bits.append(((vector_lane * (1 << (col + 1))) >> 16) & 1)
                    self.assertEqual(bits[0] + 2 * bits[1] + 4 * bits[2] - 4,
                                     codes[row][group * 8 + col])

    def test_single_tile_size_format_identity_and_big_endian_scale(self):
        codes = [[0] * 64 for _ in range(8)]
        blob = pack_dense_int3_tiles_v1(codes, [[1.0]])

        self.assertEqual(FORMAT_ID, "tensor64.dense-int3-tiles.v1")
        self.assertEqual(TILE_CODE_BYTES, 192)
        self.assertEqual(packed_size(8, 64), 194)
        self.assertEqual(len(blob), 192 + 2)
        self.assertEqual(blob[192:], b"\x3c\x00")  # IEEE binary16 1.0, big-endian
        # q=0 maps to biased u=4, so only plane 2 is set in each group.
        self.assertEqual(blob[:16], bytes(16))
        self.assertEqual(blob[16:24], b"\xff" * 8)

    def test_all_eight_codes_exhaustively_roundtrip(self):
        # Every 3-bit pattern appears 64 times, including both saturation ends.
        codes = [[((row * 64 + col) % 8) - 4 for col in range(64)] for row in range(8)]
        blob = pack_dense_int3_tiles_v1(codes, [[0.5]])
        decoded_codes, decoded_scales = unpack_dense_int3_tiles_v1(blob, 8, 64)
        self.assertEqual(decoded_codes, codes)
        self.assertEqual(decoded_scales, [[0.5]])

    def test_seeded_random_multi_tile_roundtrip_and_tile_order(self):
        rng = random.Random(20261014)
        rows, cols = 24, 192
        codes = [[rng.randrange(-4, 4) for _ in range(cols)] for _ in range(rows)]
        scales = [[0.125, 0.5, 1.25], [2.0, 3.5, 4.0], [0.25, 0.75, 8.0]]
        blob = pack_dense_int3_tiles_v1(codes, scales)
        decoded_codes, decoded_scales = unpack_dense_int3_tiles_v1(blob, rows, cols)

        self.assertEqual(len(blob), packed_size(rows, cols))
        self.assertEqual(len(blob), 9 * 192 + 3 * 3 * 2)
        self.assertEqual(decoded_codes, codes)
        expected_scales = [[struct.unpack(">e", struct.pack(">e", value))[0] for value in row] for row in scales]
        self.assertEqual(decoded_scales, expected_scales)
        # Scale records serialize col-tile-major, row-tile-major after all code bytes.
        scale_start = rows * cols * 3 // 8
        serialized = [blob[scale_start + i * 2: scale_start + i * 2 + 2] for i in range(9)]
        self.assertEqual(serialized, [
            struct.pack(">e", scales[r][c])
            for c in range(3)
            for r in range(3)
        ])

    def test_code_boundaries_and_group_tile_boundaries(self):
        rows, cols = 16, 128
        codes = [[0] * cols for _ in range(rows)]
        codes[0][0] = -4
        codes[0][7] = 3
        codes[0][8] = -3
        codes[7][63] = 2
        codes[8][64] = -1
        codes[15][127] = 3
        decoded_codes, decoded_scales = unpack_dense_int3_tiles_v1(
            pack_dense_int3_tiles_v1(codes, [[0.25, 0.5], [1.0, 2.0]]), rows, cols
        )
        self.assertEqual(decoded_codes, codes)
        self.assertEqual(decoded_scales, [[0.25, 0.5], [1.0, 2.0]])

    def test_fp16_scale_boundaries_and_rounding(self):
        smallest_subnormal = 2.0 ** -24
        scales = [[smallest_subnormal, 65504.0]]
        codes = [[-4] * 128 for _ in range(8)]
        blob = pack_dense_int3_tiles_v1(codes, scales)
        decoded_codes, decoded_scales = unpack_dense_int3_tiles_v1(blob, 8, 128)
        self.assertEqual(decoded_codes, codes)
        self.assertEqual(decoded_scales, [[smallest_subnormal, 65504.0]])

        rounded = pack_dense_int3_tiles_v1([[0] * 64 for _ in range(8)], [[1.0007]])
        _, rounded_scales = unpack_dense_int3_tiles_v1(rounded, 8, 64)
        self.assertEqual(rounded_scales[0][0], struct.unpack(">e", struct.pack(">e", 1.0007))[0])

    def test_rejects_invalid_geometry_and_malformed_matrices(self):
        with self.assertRaises(ValueError):
            packed_size(7, 64)
        with self.assertRaises(ValueError):
            packed_size(8, 63)
        with self.assertRaises(ValueError):
            packed_size(True, 64)
        with self.assertRaises(ValueError):
            pack_dense_int3_tiles_v1([[0] * 64 for _ in range(7)], [[1.0]])
        with self.assertRaisesRegex(ValueError, "rectangular"):
            pack_dense_int3_tiles_v1([[0] * 64 for _ in range(7)] + [[0] * 63], [[1.0]])
        with self.assertRaisesRegex(ValueError, "tile_scales shape"):
            pack_dense_int3_tiles_v1([[0] * 64 for _ in range(8)], [[1.0, 2.0]])

    def test_rejects_bad_codes_and_scales(self):
        base = [[0] * 64 for _ in range(8)]
        for bad_code in (-5, 4, 1.5, True):
            codes = [row[:] for row in base]
            codes[3][17] = bad_code
            with self.subTest(bad_code=bad_code), self.assertRaises(ValueError):
                pack_dense_int3_tiles_v1(codes, [[1.0]])

        for bad_scale in (0.0, -1.0, float("nan"), float("inf"), True, 2.0 ** -25, 1.0e9):
            with self.subTest(bad_scale=bad_scale), self.assertRaises(ValueError):
                pack_dense_int3_tiles_v1(base, [[bad_scale]])

    def test_rejects_bad_blob_size_dimensions_and_encoded_scales(self):
        blob = pack_dense_int3_tiles_v1([[0] * 64 for _ in range(8)], [[1.0]])
        for bad in (blob[:-1], blob + b"\x00"):
            with self.subTest(length=len(bad)), self.assertRaisesRegex(ValueError, "size mismatch"):
                unpack_dense_int3_tiles_v1(bad, 8, 64)
        with self.assertRaises(ValueError):
            unpack_dense_int3_tiles_v1(blob, 7, 64)
        with self.assertRaises(ValueError):
            unpack_dense_int3_tiles_v1(object(), 8, 64)

        code_bytes = bytearray(blob)
        code_bytes[-2:] = b"\x00\x00"  # zero scale is invalid
        with self.assertRaisesRegex(ValueError, "encoded tile scale"):
            unpack_dense_int3_tiles_v1(code_bytes, 8, 64)
        code_bytes[-2:] = b"\x7e\x00"  # positive infinity in binary16
        with self.assertRaisesRegex(ValueError, "encoded tile scale"):
            unpack_dense_int3_tiles_v1(code_bytes, 8, 64)


if __name__ == "__main__":
    unittest.main()
