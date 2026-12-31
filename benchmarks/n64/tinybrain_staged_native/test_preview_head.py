"""The two-step output layer: file formats read back, the fit's shortlist, and the guest's selection."""
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

import preview_head as pv

HERE = Path(__file__).resolve().parent


def table(rng, rows):
    """Q6_K blocks with random weights and scales, and factors like the published ones."""
    blocks = rng.integers(0, 256, (rows * 3, 210), np.uint8)
    m = rng.integers(2312, 16833, (rows, 3))
    m = np.where(m < 16384, m & ~7, m & ~15) * rng.choice([-1, 1], (rows, 3))
    blocks[:, 208:] = np.frombuffer((m / 2**27).astype("<f2").tobytes(), np.uint8).reshape(-1, 2)
    return blocks


class Preview(unittest.TestCase):
    def test_rows(self):
        """A row's bytes, read as the kernel reads them, give the GGUF weights."""
        blocks = table(np.random.default_rng(1), 8)
        low, top, scale, m = pv.split(blocks)
        out = pv.pack_rows(low, top, scale, m)
        self.assertEqual(out.shape, (8, pv.ROW))
        got = np.zeros((8, 768), int)
        for g in range(48):
            for k in range(8):
                a, b = out[:, 8 * g + k].astype(int), out[:, 384 + 8 * (g // 2) + k].astype(int) >> 2 * (g % 2)
                got[:, 16 * g + k] = (a & 15) + 16 * (b & 3) - 32
                got[:, 16 * g + 8 + k] = (a >> 4) + 16 * (b >> 4 & 3) - 32
        from gguf.constants import GGMLQuantizationType
        from gguf.quants import dequantize
        step = np.repeat(np.where(scale > 127, scale.astype(int) - 256, scale), 16, 1) * np.repeat(m, 256, 1) / 2**27
        want = dequantize(blocks, GGMLQuantizationType.Q6_K).reshape(8, 768)
        np.testing.assert_allclose(got * step, want, rtol=1e-6)
        self.assertEqual(np.frombuffer(out[:, 624:].tobytes(), ">i2").tolist(), m.ravel().tolist())

    def test_scan_blocks(self):
        rng = np.random.default_rng(2)
        code, scale = rng.integers(0, 4, (3, 16, 192)), rng.integers(-128, 128, (3, 16, 12))
        m, bias = rng.integers(-32768, 32768, (3, 16)), rng.integers(-128, 128, (3, 16))
        with self.assertRaises(ValueError):
            pv.pack_scan(code, scale, m | 1, bias)
        m[:, 7] &= ~15
        out = pv.pack_scan(code, scale, m, bias).astype(int)
        for r in range(16):
            for c in range(192):
                group, pair = c // 4, c % 4 // 2
                byte = out[:, 16 * group + 2 * (r % 8) + pair + (r < 8)]
                value = (byte >> 4 if r > 7 else byte & 15) >> 2 * (c % 2) & 3
                want = code[:, r, c] ^ (2 if r > 7 and c % 2 else 0)
                self.assertEqual(value.tolist(), want.tolist(), (r, c))
                self.assertEqual(out[:, 784 + 16 * (c // 16) + r].tolist(), (scale[:, r, c // 16] & 255).tolist())
        self.assertEqual((out[:, 976:992:2] << 8 | out[:, 977:992:2]).tolist(), (m[:, 8:] & 0xffff).tolist())
        self.assertEqual((out[:, 992:] & 255).tolist(), (bias & 255).tolist())

    def test_fit(self):
        """States from a small space: the best row must be near the top of the preview."""
        rng = np.random.default_rng(3)
        weights = rng.normal(size=(2048, 768)).astype(np.float32) * .05
        states = (rng.normal(size=(300, 40)) @ rng.normal(size=(40, 768)) + .5).astype(np.float32)
        p = pv.fit(weights, states[:200])
        worst = 0
        for x in states[200:]:
            q, alpha = pv.prepare(x)
            y = pv.rotate(p["turn"], p["turn_scale"], p["middle"], q, alpha)
            score = (np.repeat(p["scale"], 16, 1) * (p["code"] - 1.53125)) @ y * p["m"]
            best = int((weights @ x).argmax())
            centred = weights @ (x - states[:200].mean(0))
            self.assertGreater(np.corrcoef(score, centred)[0, 1], .8)
            worst = max(worst, int((score > score[best]).sum()))
        self.assertLess(worst, 768)
        self.assertLess(p["beta"], 32768)

    def test_best(self):
        """The guest's list of the best rows and its heap against numpy."""
        with tempfile.TemporaryDirectory(dir=os.environ.get("T64_SCRATCH")) as scratch:
            source, library = Path(scratch) / "best.c", Path(scratch) / "best.so"
            source.write_text("#include <stdint.h>\n#include <string.h>\n#define PV_HOST\n#define static\n"
                              + (HERE / "preview_head.inc").read_text())
            subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-O1", "-o", library, source], check=True)
            lib = ctypes.CDLL(str(library))
            size = 4 * 4096 + 2 * 1024 + 16
            rng = np.random.default_rng(4)
            for i in range(60):
                scale = (40, 700, 5000, 1e6)[i % 4]
                score = np.clip(rng.normal(size=pv.ROWS) * scale, -32768, 32767).astype(np.int16)
                if i % 5 == 0:
                    score.sort()
                best, limit = np.zeros(size // 4, np.int32), -32768
                at = best.ctypes.data_as(ctypes.c_void_p)
                for first in range(0, pv.ROWS, 256):
                    s = score[first:first + 256].copy()
                    flags = np.packbits((s >= limit).reshape(16, 16), axis=1, bitorder="little").copy()
                    limit = lib.pv_offer(at, s.ctypes.data_as(ctypes.c_void_p), flags.ctypes.data_as(ctypes.c_void_p), first)
                lib.pv_trim(at)
                self.assertEqual(int(best[4096 + 512]), pv.KEEP)
                key = best[:pv.KEEP]
                token = 65535 - (key & 65535)
                self.assertEqual(len(set(token.tolist())), pv.KEEP)
                self.assertEqual((key >> 16).tolist(), score[token].tolist())
                least = np.sort(score)[-pv.KEEP]
                self.assertTrue(set(np.flatnonzero(score >> 6 > least >> 6).tolist()) <= set(token.tolist()))
                self.assertEqual(int((key >> 22).min()), int(least >> 6))
                value = rng.integers(-2**31 + 1, 2**31, pv.KEEP).astype(np.int32)
                top = np.zeros((64, 2), np.int32)
                lib.pv_highest(top.ctypes.data_as(ctypes.c_void_p), 64, value.ctypes.data_as(ctypes.c_void_p),
                               key.copy().ctypes.data_as(ctypes.c_void_p), pv.KEEP)
                order = np.argsort(value)[-64:]
                self.assertEqual(sorted(top[:, 0].tolist()), value[order].tolist())
                self.assertEqual(set(top[:, 1].tolist()), set(key[order].tolist()))


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
