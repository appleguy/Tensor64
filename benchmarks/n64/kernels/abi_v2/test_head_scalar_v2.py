import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST comparison of independent packed byte decode against C candidate."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import head_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import test_head_float_selection_v2 as fixture
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k


class ScalarHead(fixture.FloatHead):
    def test_scalar_rounding_tie(self):
        weights = np.full((8, 128), .9999, np.float32)
        weights[:, :64] = np.float32(7 / 32768)
        weights[0, 0] = np.float32(6 / 32768)
        _, codes, scales = k.matrix(weights)
        acts = np.full(128, 8191, np.int16)
        acts[:64] = 0
        acts[:3] = 512
        scores, logits, token = scalar.head(8, 128, bytes(codes), bytes(scales), acts, 1.0)
        self.assertGreater(scores[1], scores[0])
        self.assertTrue(all(value == logits[0] for value in logits))
        self.assertEqual(token, 0)

    def test_random_packed_heads(self):
        rng = np.random.default_rng(340)
        for rows, cols in ((8, 64), (16, 128), (24, 192)):
            for _ in range(8):
                weights = rng.uniform(-0.5, 0.5, (rows, cols)).astype(np.float32)
                matrix, codes, scales = k.matrix(weights)
                acts = rng.integers(-8191, 8192, cols, dtype=np.int16)
                sums = acts.astype(np.int32).reshape(-1, 64).sum(axis=1).astype(np.int32)
                q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 0.003, cols)
                scores, expected, expected_token = scalar.head(rows, cols, bytes(codes), bytes(scales), acts, q.scale)
                actual_scores = np.zeros(rows, np.int32)
                self.assertEqual(self.lib.t64_gemv_i4_q6_checked(C.byref(matrix), C.byref(q), k.ptr(actual_scores, C.c_int32)), 0)
                np.testing.assert_array_equal(actual_scores, scores)
                logits = np.zeros(rows, np.float32)
                token = C.c_uint32()
                self.assertEqual(self.lib.t64_head_stage_b(C.byref(matrix), C.byref(q), k.ptr(logits, C.c_float), rows, C.byref(token)), 0)
                np.testing.assert_array_equal(logits.view(np.uint32), np.asarray(expected).view(np.uint32))
                self.assertEqual(token.value, expected_token)

    def test_rejects_malformed_storage(self):
        with self.assertRaises(ValueError):
            scalar.head(8, 64, b'', b'', [0] * 64, 1.0)


if __name__ == '__main__':
    unittest.main()
