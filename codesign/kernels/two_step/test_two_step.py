"""The CPU half against the numpy model; the programs' words are checked by `kernel.py` and `rescore.py` in the emulator."""
import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernel
import rescore


class TwoStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        lib = cls.folder.name + "/two_step.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-O1", "-Wall", "-Werror", "-ffp-contract=off", "-o", lib, HERE / "two_step.c"], check=True)
        cls.c = ctypes.CDLL(lib)
        cls.c.two_step_second.restype = ctypes.c_float

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def image(self, x):
        out = np.zeros(4096, np.int16)
        size = self.c.two_step_first(out.ctypes.data_as(ctypes.c_void_p), x.ctypes.data_as(ctypes.c_void_p), len(x))
        return out, size

    def test_first_image(self):
        r = np.random.default_rng(1)
        for cols in (64, 96, 128, 256, 384, 480, 512, 640, 768, 1024):
            where = kernel.shape(cols)
            x = (r.normal(size=cols) * np.exp(r.normal(size=cols))).astype(np.float32)
            out, size = self.image(x)
            self.assertEqual(size, where["first"])
            code = out[:cols] // np.tile([16, 4], cols // 2).astype(np.int16)
            self.assertLessEqual(np.abs(code.reshape(-1, 32)).sum(1).max(), kernel.LIMIT)
            self.assertLessEqual(np.abs(code - kernel.encode(x)).max(), 1)
            want = np.frombuffer(kernel.dmem(code, where, 0, 0, 0, 0)[:size], ">i2")
            np.testing.assert_array_equal(out[:size // 2], want)

    def test_zero_input(self):
        out, size = self.image(np.zeros(512, np.float32))
        self.assertFalse(out[:512].any())
        self.assertEqual(size, 1104)

    def test_second_codes_fit(self):
        r = np.random.default_rng(2)
        for x in (r.normal(size=512), np.ones(512), np.zeros(512)):
            x, code = x.astype(np.float32), np.zeros(512, np.int16)
            self.c.two_step_second(code.ctypes.data_as(ctypes.c_void_p), x.ctypes.data_as(ctypes.c_void_p), 512)
            self.assertLessEqual(np.abs(code.astype(int)).sum(), rescore.TOTAL)
            self.assertLessEqual(np.abs(code - rescore.encode(x)[0]).max(), 1)

    def test_shortlist_is_the_best_rows(self):
        r = np.random.default_rng(3)
        for spread in (3, 400):                                     # many ties, few ties
            score = np.rint(r.normal(size=32000) * spread).astype(np.int16)
            keep, threshold = (ctypes.c_int32 * 129)(), -32768
            self.c.two_step_clear(keep)
            for at in range(0, 32000, 256):
                out = np.zeros(272, np.int16)
                out[:256] = score[at:at + 256]
                out[256:] = np.packbits(out[:256] >= threshold, bitorder="little").view("<u2").view(np.int16)
                threshold = self.c.two_step_offer(keep, out.ctypes.data_as(ctypes.c_void_p), 16, at)
            rows = np.zeros(128, np.uint16)
            self.assertEqual(self.c.two_step_rows(keep, rows.ctypes.data_as(ctypes.c_void_p)), 128)
            want = np.sort(np.lexsort((np.arange(32000), -score))[:128])
            np.testing.assert_array_equal(rows, want)

    def test_margin_covers_every_row(self):
        r = np.random.default_rng(4)
        q, scale = r.integers(-127, 128, (512, 256)), r.integers(1, 32768, (512, 8))
        weight = (scale * np.abs(q).reshape(512, 8, 32).sum(2)).sum(1).max()
        for _ in range(20):
            x = r.normal(size=256)
            code, step = rescore.encode(x)
            exact = (q * np.repeat(scale, 32, 1)) @ x / step / 512
            error = np.abs(rescore.scores(code, q, scale) - exact).max()
            self.assertLessEqual(error, rescore.margin(code, weight, scale.sum(1).max()))


if __name__ == "__main__":
    unittest.main()
