"""CPU parity and format checks for the additive signed Q0.15 tile-scale export."""
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import export_tile_bits_v1 as ex
from experiments.t64_quality.qat_bits_v1 import fake_quantize_tile_bits


class FixedScaleExport(unittest.TestCase):
    def test_fp16_default_keeps_existing_bytes(self):
        rng = np.random.default_rng(2026)
        weights = (rng.standard_normal((16, 128)) * 0.03).astype(np.float32)
        expected = {
            3: "d8acf93355df572d529cbd40c8bf4d0f4d16255c3227320b5809437b163fd2e8",
            4: "6709958127222e36912eda95f8e883ff67782d950f9c048bf7e4cc95d18d00ec",
        }
        for bits, digest in expected.items():
            with self.subTest(bits=bits):
                blob = ex.pack_tiles(weights, bits)
                self.assertEqual(blob, ex.pack_tiles_f16(weights, bits))
                self.assertEqual(hashlib.sha256(blob).hexdigest(), digest)
                np.testing.assert_array_equal(ex.unpack_tiles(blob, 16, 128),
                                              ex.unpack_tiles_f16(blob, 16, 128))

    def test_q15_dequant_matches_qat_codes_and_scale_error_bound(self):
        rng = np.random.default_rng(41)
        weights = (rng.standard_normal((16, 192)) * 0.04).astype(np.float32)
        rows, cols = weights.shape
        for bits in (3, 4):
            with self.subTest(bits=bits):
                fp16_blob = ex.pack_tiles(weights, bits, "fp16")
                q15_blob = ex.pack_tiles(weights, bits, "q15")
                n_code = rows * cols // 2
                self.assertEqual(q15_blob[:n_code], fp16_blob[:n_code])

                qat = fake_quantize_tile_bits(torch.from_numpy(weights), bits).numpy()
                deq = ex.unpack_tiles_q15(q15_blob, rows, cols)
                scales = ex.tile_scales_f32(weights, bits)
                tiles = weights.reshape(rows // 8, 8, cols // 64, 64).swapaxes(1, 2)
                qmin, qmax = ex.code_range(bits)
                codes = np.clip(np.round(tiles / scales[:, :, None, None]), qmin, qmax).astype(np.int16)
                q15_raw = np.frombuffer(q15_blob[n_code:], dtype=">i2").astype(np.int32)
                q15_scales = q15_raw.reshape(cols // 64, rows // 8).T.astype(np.float32) / np.float32(32768)
                expected = (codes.astype(np.float32) * q15_scales[:, :, None, None]
                            ).swapaxes(1, 2).reshape(rows, cols)
                np.testing.assert_array_equal(deq, expected)

                scale_error = np.abs(q15_scales - scales)
                tile_bound = np.abs(codes.astype(np.float32)) * scale_error[:, :, None, None]
                matrix_bound = tile_bound.swapaxes(1, 2).reshape(rows, cols)
                actual_error = np.abs(deq - qat)
                self.assertLessEqual(float(np.max(actual_error - matrix_bound)), 2e-7)

    def test_q15_scale_metadata_is_big_endian_and_tile_ordered(self):
        weights = np.empty((16, 192), dtype=np.float32)
        tile_maxima = np.array([[0.07, 0.11, 0.17], [0.23, 0.31, 0.41]], dtype=np.float32)
        for tr in range(2):
            for tc in range(3):
                weights[tr * 8:(tr + 1) * 8, tc * 64:(tc + 1) * 64] = tile_maxima[tr, tc]
        bits = 4
        scales = ex.tile_scales_f32(weights, bits)
        expected = np.rint(scales.T.astype(np.float64) * 32768).astype(">i2").tobytes()
        blob = ex.pack_tiles(weights, bits, scale_format="q15")
        n_code = weights.size // 2
        self.assertEqual(blob[n_code:], expected)
        self.assertEqual(len(blob), ex.packed_bytes(*weights.shape, bits))

    def test_q15_rejects_invalid_format_zero_and_overflow_scales(self):
        weights = np.ones((8, 64), dtype=np.float32) * 0.1
        with self.assertRaisesRegex(ValueError, "scale_format"):
            ex.pack_tiles(weights, 4, "q7")
        with self.assertRaisesRegex(ValueError, "scale_format"):
            ex.unpack_tiles(b"", 8, 64, "q7")
        with self.assertRaisesRegex(ValueError, "Q0.15"):
            ex.pack_tiles(np.zeros((8, 64), dtype=np.float32), 4, "q15")
        with self.assertRaisesRegex(ValueError, "Q0.15"):
            ex.pack_tiles(np.full((8, 64), 7.0, dtype=np.float32), 4, "q15")

        valid = bytearray(ex.pack_tiles(weights, 4, "q15"))
        valid[-2:] = b"\x00\x00"
        with self.assertRaisesRegex(ValueError, "positive"):
            ex.unpack_tiles_q15(bytes(valid), 8, 64)

    def test_q15_model_logit_parity_for_int3_and_int4(self):
        small = dict(vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32,
                     shared_ffn_hidden=64, n_physical_layers=1, loops=1, max_seq_len=32)
        for bits in (3, 4):
            with self.subTest(bits=bits):
                result = ex.parity_check(bits=bits, cfg_overrides=small, scale_format="q15")
                exported = result["q15_scale_export"]
                self.assertEqual(result["scale_format"], "q15")
                self.assertLess(exported["max_abs_logit_diff"],
                                0.05 * exported["ref_logit_absmax"] + 1e-3)


if __name__ == "__main__":
    unittest.main()
