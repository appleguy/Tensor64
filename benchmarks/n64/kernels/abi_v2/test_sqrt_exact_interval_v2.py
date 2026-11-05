import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST-only exact rational interval check for the isolated sqrt candidate."""
import ctypes
from fractions import Fraction
import hashlib
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'sqrt_f32_v2.c'
PIN = '73f658def3de2899b19393fef2d4265f981347f60b3771c8879ee4de00442035'


def value(bits):
    exponent, mantissa = (bits >> 23) & 255, bits & 0x7fffff
    if exponent:
        mantissa |= 1 << 23
        power = exponent - 150
    else:
        power = -149
    return Fraction(mantissa << power, 1) if power >= 0 else Fraction(mantissa, 1 << -power)


class ExactInterval(unittest.TestCase):
    def test_nearest_even_interval(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), PIN)
        rng = random.Random(0x34051)
        inputs = {rng.randrange(1, 0x7f800000) for _ in range(20000)}
        for exponent in range(255):
            for mantissa in (0, 1, 0x3fffff, 0x400000, 0x7ffffe, 0x7fffff):
                bits = exponent * (1 << 23) + mantissa
                if 0 < bits < 0x7f800000:
                    inputs.add(bits)
        with build.TemporaryDirectory() as td:
            lib = Path(td) / 'candidate.dylib'
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-dynamiclib', str(SOURCE), '-o', str(lib)], check=True)
            fn = ctypes.CDLL(str(lib)).sco340_sqrt_f32_bits
            fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
            fn.restype = ctypes.c_int
            for bits in inputs:
                out = ctypes.c_uint32()
                self.assertEqual(fn(bits, ctypes.byref(out)), 0)
                y = out.value
                self.assertGreater(y, 0)
                self.assertLess(y, 0x7f7fffff)
                x = value(bits)
                lower = (value(y - 1) + value(y)) / 2
                upper = (value(y) + value(y + 1)) / 2
                # Squaring positive exact midpoints tests nearest, including ties-to-even.
                self.assertTrue(x > lower * lower or (x == lower * lower and y % 2 == 0), hex(bits))
                self.assertTrue(x < upper * upper or (x == upper * upper and y % 2 == 0), hex(bits))
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), PIN)
        print(f'exact rational intervals checked: {len(inputs)}')


if __name__ == '__main__':
    unittest.main()
