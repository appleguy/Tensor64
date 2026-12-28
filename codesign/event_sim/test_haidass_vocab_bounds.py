"""Exercise real signed-byte limits, binary32 ties, and causal PI ranges."""
from itertools import product
import unittest

import numpy as np

from codesign.event_sim.haidass_vocab_bounds import (
    BAND, MODES, WIDTH, admissible, bounds, evaluate, geometry, score,
)


class HeadBoundsTest(unittest.TestCase):
    def test_exhaustive_three_column_endpoints(self):
        act = np.array([-2047, 0, 19], np.int16)
        for radix in (4, 8, 16):
            high = np.array([[-128//radix, -1, 127//radix]]*3, np.int8)
            coef = np.array([-0.125, -0.0, 0.125], np.float32)
            coarse, lo, hi = bounds(high, act, coef, radix)
            values = np.array([score(coarse + np.dot(a, act), coef)
                               for a in product(range(radix), repeat=3)])
            np.testing.assert_array_equal(lo, values.min(axis=0))
            np.testing.assert_array_equal(hi, values.max(axis=0))

    def test_binary32_tie_winner_and_anchor(self):
        # The lower-bound witness is ID 2. Its exact result rounds to the
        # same binary32 score as ID 0, which must remain eligible.
        values = score(np.array([16777217, 16777212, 16777216]), np.float32(1))
        lo = np.array([16777213, 16777212, 16777216], np.float32)
        hi = np.array([16777216, 16777212, 16777216], np.float32)
        for mode in MODES[:4]:
            ids, exact = admissible(lo,hi,lambda ids: values[ids],mode,band=2)
            self.assertEqual(ids[exact.argmax()], 0)
            self.assertNotIn(1, ids if mode != "online_band" else ids[2:])

    def test_reconstructed_bits_including_negative_floor_and_zero(self):
        rng = np.random.default_rng(278)
        weights = rng.integers(-128,128,(BAND*2,WIDTH),dtype=np.int8)
        act = rng.integers(-2047,2048,WIDTH,dtype=np.int16)
        weights[0], weights[1] = -1, -128
        scale = rng.uniform(-0.5,0.5,BAND*2).astype(np.float32)
        scale[0], scale[1] = -0.0, 0.0
        result = evaluate(weights,scale,act,np.float32(0.0002))
        self.assertIn(result["winner"], range(BAND*2))
        tied = evaluate(weights,scale,np.zeros(WIDTH,np.int16),np.float32(0))
        self.assertEqual(tied["winner"],0)
        self.assertEqual(tied["score_bits"],0x80000000)

    def test_geometry_cross_decision_boundary(self):
        ids = np.array([126,127,128,129])
        g = geometry(ids,5,BAND*4, mode="two_pass")
        self.assertEqual(g["fine_bytes"], 4*192)
        self.assertEqual(g["fine_fragments"], 1)
        for mode, n in (("online_band",2),("online_row",4),("anchor",3)):
            g = geometry(ids,5,BAND*4,mode=mode,anchor=127)
            self.assertEqual(g["fine_bytes"],4*192)
            self.assertEqual(g["causal_fine_fragments"],n)
        wide = geometry(ids,5,BAND*4,cluster=8,mode="online_row")
        self.assertEqual(wide["fine_bytes"],16*192)
        self.assertEqual(wide["causal_fine_fragments"],2)


if __name__ == "__main__":
    unittest.main()
