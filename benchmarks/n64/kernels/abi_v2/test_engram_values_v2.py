import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST synthetic composition: real address, packed lookup and scale code."""
import ctypes as c
import pathlib
import subprocess
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
U = c.c_uint32

class Values(unittest.TestCase):
    def test_composition_and_late_error(self):
        with build.TemporaryDirectory() as td:
            lib = pathlib.Path(td) / 'values.dylib'
            names = ('engram_address_v2.c', 'engram_context_v2.c', 'engram_lookup_v2.c',
                     'engram_scale_v2.c', 'engram_values_v2.c')
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-shared', *(str(HERE/n) for n in names), '-o', str(lib)], check=True)
            fn = c.CDLL(str(lib)).engram_values_v2
            P = c.POINTER
            fn.argtypes = [P(U), c.c_size_t, P(U), c.c_size_t, c.c_size_t, U, P(U), U,
                           P(c.c_uint8), c.c_size_t, P(U), P(c.c_int8), P(c.c_uint16),
                           P(c.c_float), P(c.c_float)]
            fn.restype = c.c_int
            row = bytes([0x99]*32 + [0x38, 0x00])
            table = (c.c_uint8*34).from_buffer_copy(row)
            tokens = (U*2)(1, 2); mult = (U*3)(1, 3, 5)
            indices = (U*2)(); codes = (c.c_int8*128)(); scales = (c.c_uint16*2)()
            scratch = (c.c_float*128)(); out = (c.c_float*128)(*([-7]*128))
            args = [None, 0, tokens, 2, 2, 16, mult, 1, table, 34, indices, codes, scales, scratch, out]
            self.assertEqual(fn(*args), 0)
            self.assertEqual(list(out), [0.5]*128)
            rows = 17
            table2 = (c.c_uint8*(rows*34)).from_buffer_copy(row*rows)
            args[7:10] = [rows, table2, len(table2)]
            self.assertEqual(fn(*args), 0)
            self.assertNotEqual(indices[0], indices[1])
            bad = indices[1]*34 + 32
            table2[bad] = 0x7c; table2[bad+1] = 0
            for i in range(128): out[i] = -7
            self.assertEqual(fn(*args), -1)
            self.assertEqual(list(out), [-7]*128)
            self.assertEqual(fn(*args[:-1], None), -1)

if __name__ == '__main__': unittest.main()
