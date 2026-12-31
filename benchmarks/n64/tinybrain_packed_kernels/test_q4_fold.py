"""q4_fold.py: multipliers decode to the original scales, and row sums stay close."""
import unittest

import numpy as np

import q4_fold as qf


def band(rng, tiles=24, low=1e-5, high=2e-2):
    out = rng.integers(0, 256, (tiles, qf.TILE), np.uint8)
    scale = np.exp(rng.uniform(np.log(low), np.log(high), (tiles, 16))).astype(">f2")
    out[:, qf.WEIGHTS:] = np.frombuffer(scale.tobytes(), np.uint8).reshape(tiles, 32)
    return out.tobytes(), scale.astype(np.float64)


class TestFold(unittest.TestCase):
    def test_values(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            raw, scale = band(rng)
            new, e = qf.fold_band(raw)
            a, b = (np.frombuffer(x, np.uint8).reshape(24, -1) for x in (raw, new))
            self.assertTrue((a[:, :qf.WEIGHTS] == b[:, :qf.WEIGHTS]).all())
            code = np.frombuffer(b[:, qf.WEIGHTS:].tobytes(), ">i2").reshape(24, 16).astype(float)
            code[:, 8:] *= -1
            error = np.abs(code - scale * 2.0 ** e)
            self.assertLessEqual(error[:-1].max(), .5)
            self.assertLessEqual(error[-1].max(), 1.5)      # low bits carry e
            self.assertGreater(np.abs(code).max(), 16000)
            self.assertEqual(sum((int(code[-1, k]) & 1) << k for k in range(8)), e)

    def test_edges(self):
        zero = bytes(2 * qf.TILE)
        self.assertEqual(qf.fold_band(zero), (zero, 0))
        for bad in (np.inf, 40000.):
            raw = np.zeros((1, qf.TILE), np.uint8)
            raw[0, qf.WEIGHTS:qf.WEIGHTS+2] = np.frombuffer(np.array([bad], ">f2").tobytes(), np.uint8)
            with self.assertRaises(ValueError):
                qf.fold_band(raw.tobytes())
        with self.assertRaises(ValueError):
            qf.fold_band(b"x" * 100)


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
