"""Source-bound negative control: the existing e2e reader is not the INT4 reader."""
import hashlib
from pathlib import Path
import unittest

import numpy as np
import export_tile_bits_v2 as exporter

ROOT = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
CORE = ROOT / 'benchmarks/n64/e2e_decoder_v1/e2e_core.c'
HEADER = ROOT / 'benchmarks/n64/e2e_decoder_v1/e2e_core.h'
HERE = Path(__file__).parent
HASHES = {
    CORE: '0e5b62bb4d8f867e289d1e265235869a2b76101d0ac207c27cbd95bd7ea37c0b',
    HEADER: '7d5283ab69d13e3258791b1978c008eb9574ef9381b9e74faa43daf7681460ee',
    HERE / 'export_tile_bits_v2.py': '3365160aef72157575aaf73040acfcf44718da6a4293239732adc3e712a1d457',
}


class EngramRowFormatGap(unittest.TestCase):
    def test_existing_reader_cannot_consume_packed_rows(self):
        for path, expected in HASHES.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, str(path))
        source = CORE.read_text()
        self.assertIn('idx[i] * 66, 66', source)
        self.assertIn('(int8_t)row[d] * sc', source)
        self.assertIn('row[64] << 8', source)
        rows = np.stack([np.full(64, .02, np.float32),
                         np.full(64, -.02, np.float32),
                         np.full(64, .01, np.float32)])
        blob = exporter.pack_rows_int4_fp16(rows)
        self.assertEqual(len(blob), 3 * 34)
        # Reader stride 66 points into row 1's scale, not row 1's start.
        self.assertNotEqual(blob[66:68], blob[34:36])
        # Reader's first-row scale bytes are actually packed codes of row 1.
        self.assertEqual(blob[64:66], blob[34 + 30:34 + 32])
        self.assertNotEqual(blob[64:66], blob[32:34])
        decoded = exporter.unpack_rows_int4_fp16(blob, 3)
        self.assertGreater(float(decoded[0, 0]), 0)
        self.assertLess(float(decoded[1, 0]), 0)


if __name__ == '__main__':
    unittest.main()
