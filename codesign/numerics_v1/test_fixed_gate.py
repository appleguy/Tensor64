import ctypes
import math
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from codesign.numerics_v1.fixed_gate import exp_q24, gate_q8
from codesign.numerics_v1.generate_gate_table import generate

HERE = Path(__file__).resolve().parent


class FixedGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp')
        root = Path(cls.tmp.name)
        source = root / 'gate.c'
        source.write_text('#include "fixed_gate.h"\n'
                          'int gate(const int16_t *x, size_t n, uint8_t *i, uint32_t *p) '
                          '{ return t64_gate_fixed(x,n,i,p); }\n')
        library = root / 'gate.dylib'
        subprocess.run(['cc', '-O2', '-dynamiclib', '-I', str(HERE), str(source), '-o', str(library)], check=True)
        cls.fn = ctypes.CDLL(str(library)).gate
        cls.fn.argtypes = [ctypes.POINTER(ctypes.c_int16), ctypes.c_size_t,
                           ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32)]
        cls.fn.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_table_and_interpolation_error(self):
        for name, contents in generate().items():
            self.assertEqual((HERE / name).read_text(), contents)
        errors = [abs(exp_q24(i) / 2**24 - math.exp(-i/256)) for i in range(4097)]
        self.assertLess(max(errors), 1/2048 + 2**-24)
        self.assertEqual(exp_q24(4097), 0)

    def test_exact_c_python_agreement(self):
        rng = random.Random(1996)
        cases = [[0], [0] * 255, [-32768, 32767], [3, 3, -32768]]
        cases += [[rng.randint(-32768, 32767) for _ in range(rng.randint(1, 255))]
                  for _ in range(250)]
        for values in cases:
            array = (ctypes.c_int16 * len(values))(*values)
            index, probability = ctypes.c_uint8(), ctypes.c_uint32()
            self.assertEqual(self.fn(array, len(values), ctypes.byref(index), ctypes.byref(probability)), 1)
            self.assertEqual((index.value, probability.value), gate_q8(values))
        self.assertEqual(gate_q8([0]), (0, 65536))
        self.assertEqual(gate_q8([0, 0]), (0, 32768))

    def test_invalid_input(self):
        with self.assertRaises(ValueError): gate_q8([])
        with self.assertRaises(ValueError): gate_q8([32768])
        self.assertEqual(self.fn(None, 0, None, None), 0)

if __name__ == '__main__':
    unittest.main()
