"""Host-only independent arithmetic check; not console timing or model parity."""
import ctypes
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCRATCH = '/Volumes/NVM/AI_Agent_Runtime/tmp'


def oracle(dot, scale):
    if scale > 0x7fffffff:
        return None
    magnitude, remainder = divmod(abs(dot * scale), 1 << 21)
    if remainder >= 1 << 20:
        magnitude += 1
    result = -magnitude if dot < 0 else magnitude
    return result if -(1 << 31) <= result < (1 << 31) else None


class CandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='t64-epilogue-', dir=SCRATCH)
        source = Path(cls.tmp.name) / 'wrapper.c'
        source.write_text('#include "codesign/numerics_v1/epilogue_candidate.h"\n'
                          'int call(int32_t d, uint32_t s, int32_t *o) '
                          '{return t64_epilogue_q16(d,s,o);}\n')
        lib = Path(cls.tmp.name) / 'candidate.dylib'
        subprocess.run(['cc', '-O2', '-shared', '-I', str(ROOT), str(source), '-o', str(lib)], check=True)
        cls.fn = ctypes.CDLL(str(lib)).call
        cls.fn.argtypes = [ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32)]
        cls.fn.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_signed_edges_and_seeded_inputs(self):
        dots = [-(1 << 31), -(1 << 31) + 1, -2097153, -2097152, -3, -1,
                0, 1, 3, 2097151, 2097152, (1 << 31) - 1]
        scales = [0, 1, (1 << 20) - 1, 1 << 20, (1 << 20) + 1,
                  (1 << 21), (1 << 31) - 1, 1 << 31, (1 << 32) - 1]
        rng = random.Random(0x743634)
        pairs = [(d, s) for d in dots for s in scales]
        pairs += [(rng.randint(-(1 << 31), (1 << 31) - 1),
                   rng.randint(0, (1 << 32) - 1)) for _ in range(10000)]
        for dot, scale in pairs:
            out = ctypes.c_int32(1234567)
            ok = self.fn(dot, scale, ctypes.byref(out))
            expected = oracle(dot, scale)
            self.assertEqual(bool(ok), expected is not None, (dot, scale))
            self.assertEqual(out.value, 1234567 if expected is None else expected, (dot, scale))
        self.assertEqual(self.fn(1, 1, None), 0)


if __name__ == '__main__':
    unittest.main()
