import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST comparison of the scalar activation boundary against pinned C source."""
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_activation_v2 as c_fixture
from benchmarks.n64.kernels.abi_v2.test_two_stage_head_v2 import quantize


class ScalarQuantBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c_fixture.Activation.setUpClass()
        cls.fixture = c_fixture.Activation()

    def test_lengths_floor_extremes_and_padding(self):
        rng = np.random.default_rng(34002)
        for length in (1, 2, 63, 64, 65, 127, 128, 129):
            samples = [np.zeros(length, np.float32),
                       rng.uniform(-1e-10, 1e-10, length).astype(np.float32),
                       rng.uniform(-100, 100, length).astype(np.float32)]
            extreme = np.zeros(length, np.float32)
            extreme[0] = np.finfo(np.float32).max
            samples.append(extreme)
            for values in samples:
                with self.subTest(length=length, max=float(np.max(np.abs(values)))):
                    expected_scale, expected_codes, expected_sums = quantize(values)
                    ok, actual, codes, sums = self.fixture.run_quant(values)
                    self.assertTrue(ok)
                    self.assertEqual(actual.cols, length)
                    self.assertEqual(np.float32(actual.scale).tobytes(), expected_scale.tobytes())
                    np.testing.assert_array_equal(codes, expected_codes)
                    np.testing.assert_array_equal(sums, expected_sums)

    def test_nonfinite_rejected_before_outputs(self):
        for bad in (np.nan, np.inf, -np.inf):
            values = np.array([1, bad, 2], np.float32)
            with self.assertRaises(ValueError):
                quantize(values)
            ok, actual, codes, sums = self.fixture.run_quant(values)
            self.assertFalse(ok)
            self.assertEqual(actual.cols, 0)
            self.assertTrue(np.all(codes == -1234))
            self.assertTrue(np.all(sums == -1234))


if __name__ == '__main__':
    unittest.main()
