from collections import Counter
import unittest

import numpy as np

from .gdn2_tick import SHAPE, STATE_SHAPE, cost, decode, fixed_update, fixture, float_update


class Gdn2TickTest(unittest.TestCase):
    def test_erase_reads_decayed_state_and_write_uses_ungated_key(self):
        state = np.zeros(STATE_SHAPE, dtype=np.float32)
        state[0, 0, 0] = 0.5
        q = np.zeros(SHAPE, dtype=np.float32)
        q[0, 0] = 0.75
        k = q.copy()
        values = q.copy()
        decay = np.full(SHAPE, np.log(0.5), dtype=np.float32)
        erase = np.full(SHAPE, 0.25, dtype=np.float32)
        write = np.full(SHAPE, 0.5, dtype=np.float32)
        args = (q, k, values, decay, erase, write)
        read, next_state = float_update(state, *args)
        expected = 0.25 + 0.75 * (0.5 * 0.75 - 0.25 * 0.75 * 0.25)
        self.assertAlmostEqual(next_state[0, 0, 0], expected)
        self.assertAlmostEqual(read[0, 0], expected * 0.75 / 8)
        clips = Counter()
        fixed_read, fixed_state = fixed_update((state * 4096).astype(np.int16), *args, 12, clips)
        self.assertAlmostEqual(fixed_state[0, 0, 0] / 4096, expected)
        self.assertAlmostEqual(fixed_read[0, 0], read[0, 0])
        self.assertEqual(sum(clips.values()), 0)

    def test_document_reset_clears_convolutions_and_matrix(self):
        inputs, signals, weights = fixture("varied")
        inputs, signals = inputs[:12], signals[:12]
        for options in ({}, {"frac": 12, "ring_dtype": np.float16}):
            split, state, _ = decode(inputs, signals, weights, (8, 4), **options)
            fresh, fresh_state, _ = decode(inputs[8:], signals[8:], weights, (4,), **options)
            whole, _, _ = decode(inputs, signals, weights, (12,), **options)
            np.testing.assert_array_equal(split[8:], fresh)
            np.testing.assert_array_equal(state[-1], fresh_state[-1])
            self.assertGreater(np.linalg.norm(whole[8:] - fresh), 0.01)

    def test_sixteen_bit_state_halves_matrix_traffic(self):
        prices = cost()
        self.assertEqual(prices["blocks"], 9)
        self.assertEqual(prices["cpu_fp32_matrix_rw_bytes_all_blocks"], 2359296)
        self.assertEqual(prices["rsp_fixed_matrix_rw_bytes_all_blocks"], 1179648)
        self.assertEqual(prices["rsp_dmem_stripe_bytes"], 1024)
        self.assertEqual(prices["rsp_dmem_stripes"], 64)
