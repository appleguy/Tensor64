"""The two-step output layer's file against the shipped tiles, and the guest's own rebuild of a band."""
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

import top_bits_head
from codesign.event_sim.v6_consumer_pack import encode_tile

HERE = Path(__file__).resolve().parent


def table(rng, rows):
    """Q6_K blocks with random weights and scales and factors like the published ones."""
    blocks = rng.integers(0, 256, (rows * 3, 210), np.uint8)
    m = rng.integers(2312, 16833, (rows, 3))
    m = np.where(m < 16384, m & ~7, m & ~15) * rng.choice([-1, 1], (rows, 3))
    blocks[:, 208:] = np.frombuffer((m / 2**27).astype("<f2").tobytes(), np.uint8).reshape(-1, 2)
    return blocks


class TopBits(unittest.TestCase):
    def test_band(self):
        rng = np.random.default_rng(1)
        rows = 512
        blocks = table(rng, rows)
        top, low, signs = top_bits_head.pack(blocks)
        self.assertEqual((top.shape, low.shape), ((rows // 16, 3936), (rows, 384)))
        signs = np.concatenate([signs, np.zeros(1504 - len(signs), np.uint8)])
        with tempfile.TemporaryDirectory(dir=os.environ.get("T64_SCRATCH")) as scratch:
            source, library = Path(scratch) / "band.c", Path(scratch) / "band.so"
            source.write_text("#include <stdint.h>\n#define TOP_HOST\n#define static\n"
                              + (HERE / "top_bits_head.inc").read_text())
            subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-O1", "-o", library, source], check=True)
            rebuild = ctypes.CDLL(str(library)).top_rebuild
            for _ in range(8):
                tokens = np.sort(rng.choice(rows, 32, replace=False))
                band = np.full(20160, 0xa5, np.uint8)
                for n, token in enumerate(tokens):
                    rebuild(band.ctypes.data_as(ctypes.c_void_p), n, int(token),
                            top[token // 16].tobytes(), low[token].tobytes(), signs.tobytes())
                shipped = b"".join(encode_tile("q6", [blocks[3 * t + slab].tobytes() for t in tokens[at:at + 8]])
                                   for slab in range(3) for at in range(0, 32, 8))
                self.assertEqual(band.tobytes(), shipped)

    def test_factor_range(self):
        blocks = table(np.random.default_rng(2), 16)
        blocks[21, 208:] = np.frombuffer(np.float16(2**-12).tobytes(), np.uint8)
        with self.assertRaises(ValueError):
            top_bits_head.pack(blocks)


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
