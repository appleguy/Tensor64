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

    def test_fp16_stored_scale_bridges_to_q15_without_reselecting_codes(self):
        weights = np.random.default_rng(742).normal(0, 0.02, (16, 192)).astype(np.float32)
        weights[:8, :64] = 0.0  # explicit all-zero sentinel tile
        fp16_blob = ex.pack_tiles(weights, 4, "fp16")
        q15_blob = ex.bridge_fp16_blob_to_q15(fp16_blob, *weights.shape)
        n_code = weights.size // 2
        self.assertEqual(q15_blob[:n_code], fp16_blob[:n_code])
        fp16_scales = np.frombuffer(fp16_blob[n_code:], dtype=">f2").astype(np.float32)
        expected_q15 = np.rint(fp16_scales.astype(np.float64) * 32768.0).astype(">i2").tobytes()
        self.assertEqual(q15_blob[n_code:], expected_q15)
        self.assertEqual(int(np.frombuffer(q15_blob[n_code:n_code + 2], dtype=">i2")[0]), 0)
        self.assertTrue(np.isfinite(ex.unpack_tiles_q15(q15_blob, *weights.shape)).all())

    def test_zero_tiny_and_unrepresentable_scale_contract(self):
        zero = np.zeros((8, 64), dtype=np.float32)
        stored = ex.pack_tiles(zero, 4, "fp16")
        q15 = ex.bridge_fp16_blob_to_q15(stored, 8, 64)
        np.testing.assert_array_equal(ex.unpack_tiles(q15, 8, 64, "q15"), zero)
        np.testing.assert_array_equal(ex.q6_tile_accumulate(0, 0), np.asarray(0))

        # The QAT 1e-8 scale floor rounds these values to all-zero codes; the
        # serialized zero sentinel exactly represents the fake-quant result.
        quantized_zero = np.full((8, 64), 1e-10, dtype=np.float32)
        tiny_zero_blob = ex.pack_tiles(quantized_zero, 4, "fp16")
        self.assertEqual(tiny_zero_blob, stored)
        ex.bridge_fp16_blob_to_q15(tiny_zero_blob, 8, 64)

        # A nonzero tile whose stored FP16 scale cannot survive Q0.15 fails closed.
        tiny_nonzero = np.full((8, 64), 1e-7, dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, "FP16 scale underflow"):
            ex.pack_tiles(tiny_nonzero, 4, "fp16")

        # Positive FP16 subnormals that round to Q0.15 zero are also rejected.
        q15_tiny = np.full((8, 64), 1e-5, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "not representable"):
            ex.bridge_fp16_blob_to_q15(ex.pack_tiles(q15_tiny, 4, "fp16"), 8, 64)

    def test_q6_floor_handles_negative_dot_products_exactly(self):
        dots = np.array([-4193792, -513, -1, 0, 1, 513, 4193792], dtype=np.int64)
        scales = np.array([32767, 5616, 511, 0, 1, 513, 32767], dtype=np.int64)
        got = ex.q6_tile_accumulate(dots, scales)
        np.testing.assert_array_equal(got, np.floor_divide(dots * scales, 512))
        with self.assertRaisesRegex(ValueError, "zero scale sentinel"):
            ex.q6_tile_accumulate(1, 0)

    def test_int4_engram_row_pack_matches_fake_quant_rows(self):
        from experiments.t64_quality.engram_v2 import fake_quant_rows
        rows = np.random.default_rng(631).normal(0, 0.02, (7, 64)).astype(np.float32)
        rows[0] = 0
        packed = ex.pack_rows_int4_fp16(rows)
        deq = ex.unpack_rows_int4_fp16(packed, len(rows))
        expected = fake_quant_rows(torch.from_numpy(rows), 4).numpy()
        np.testing.assert_allclose(deq, expected, atol=2e-5, rtol=2e-4)

    def test_q15_rejects_invalid_format_and_overflow_but_accepts_zero_tile_sentinel(self):
        weights = np.ones((8, 64), dtype=np.float32) * 0.1
        with self.assertRaisesRegex(ValueError, "scale_format"):
            ex.pack_tiles(weights, 4, "q7")
        with self.assertRaisesRegex(ValueError, "scale_format"):
            ex.unpack_tiles(b"", 8, 64, "q7")
        zero = np.zeros((8, 64), dtype=np.float32)
        zero_blob = ex.pack_tiles(zero, 4, "q15")
        np.testing.assert_array_equal(ex.unpack_tiles_q15(zero_blob, 8, 64), zero)
        with self.assertRaisesRegex(ValueError, "Q0.15"):
            ex.pack_tiles(np.full((8, 64), 7.0, dtype=np.float32), 4, "q15")

        valid = bytearray(ex.pack_tiles(weights, 4, "q15"))
        valid[-2:] = b"\x00\x00"
        with self.assertRaisesRegex(ValueError, "zero scale"):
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

    def test_q15_arch_a_moe_engram_path_parity(self):
        small = dict(
            vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32,
            shared_ffn_hidden=64, n_physical_layers=1, loops=1, max_seq_len=32,
            n_groups=1, use_moe=True, num_experts=2, expert_ffn_hidden=32, top_k=1,
            use_engram=False, head_rank=16, head_tied_input=False,
            engram_v2={"d_head": 64, "heads": 1, "orders": [2, 3],
                       "rows": [17, 19], "table_bits": 4, "seed": 0},
        )
        result = ex.parity_check(bits=4, cfg_overrides=small, scale_format="q15")
        self.assertGreater(result["packed_tensor_count"], 0)
        self.assertGreater(result["packed_parameter_elements"], 0)
        self.assertTrue(any("experts.w_gate_up" in n for n in result["packed_tensor_names"]))
        self.assertTrue(any("engram.tables." in n for n in result["packed_tensor_names"]))
        exported = result["q15_scale_export"]
        self.assertLess(exported["max_abs_logit_diff"], 0.05 * exported["ref_logit_absmax"] + 1e-3)


if __name__ == "__main__":
    unittest.main()
