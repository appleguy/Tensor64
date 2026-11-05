import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST / UNCLEAN: strict row export through the synthetic memory pipeline."""
import types
import unittest
from unittest import mock

import numpy as np

from benchmarks.n64.kernels.abi_v2 import engram_strict_export_v2 as strict
from benchmarks.n64.kernels.abi_v2 import test_memory_gate_integer_compose_v2 as composition


class StrictMemoryComposition(unittest.TestCase):
    def test_strict_export_through_memory_gate(self):
        original = strict.pack_rows_strict
        calls = []

        def pack(rows):
            blob = original(rows)
            calls.append((rows.shape, len(blob)))
            return blob

        # Replace only the composition fixture's exporter reference; the strict
        # wrapper retains its own original encoder reference.
        with mock.patch.object(composition, 'exporter',
                               types.SimpleNamespace(pack_rows_int4_fp16=pack)):
            composition.ConcatTest('test_order_and_error_atomicity').test_order_and_error_atomicity()
        self.assertEqual(calls, [((17, 64), 17 * 34)] * 4 +
                                [((23, 64), 23 * 34)] * 4)

    def test_strict_export_refuses_erased_row_before_publication(self):
        rows = np.ones((2, 64), dtype=np.float32)
        rows[1] = np.float32(1e-10)
        published = b'previous table'
        with self.assertRaisesRegex(ValueError, 'nonzero row'):
            published = strict.pack_rows_strict(rows)
        self.assertEqual(published, b'previous table')


if __name__ == '__main__':
    unittest.main()
