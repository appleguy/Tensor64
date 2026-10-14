import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.t64_quality.e2e_decoder_v1 import blobfmt as B


def rb_code(blob, rows, r, c):  # direct transcription of rb_math.c rb_code()
    t = (c // 64) * (rows // 8) + r // 8
    p = t * 256 + ((c % 64) // 4) * 16 + (r % 8) * 2
    word = (blob[p] << 8) | blob[p + 1]
    return ((word >> (4 * (c % 4))) & 15) - 8


class T(unittest.TestCase):
    def test_layout_matches_rb_math(self):
        rng = np.random.default_rng(1)
        rows, cols = 24, 128
        codes = rng.integers(-8, 8, (rows, cols))
        sc = rng.integers(1, 32768, (rows // 8, cols // 64))
        cb, sb = B.pack_tiles(codes, sc)
        for r in range(rows):
            for c in range(cols):
                self.assertEqual(rb_code(cb, rows, r, c), codes[r, c])
        for g in range(cols // 64):
            for r8 in range(rows // 8):
                t = g * (rows // 8) + r8
                self.assertEqual((sb[2 * t] << 8) | sb[2 * t + 1], sc[r8, g])
        c2, s2 = B.unpack_tiles(cb, sb, rows, cols)
        self.assertTrue((c2 == codes).all() and (s2 == sc).all())

if __name__ == "__main__":
    unittest.main()
