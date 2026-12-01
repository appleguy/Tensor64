"""HOST / UNCLEAN: conversion checks against the source-bound reader semantics."""
from pathlib import Path
import unittest

import numpy as np
import export_tile_bits_v2 as exporter
from engram_expand_v2 import expand_rows

CORE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/e2e_decoder_v1/e2e_core.c')


class ExpandRows(unittest.TestCase):
    def test_exported_normal_rows_and_all_nibbles(self):
        rows = np.stack([np.linspace(-.02, .02, 64, dtype=np.float32),
                         np.full(64, -.03, np.float32),
                         np.zeros(64, np.float32)])
        packed = exporter.pack_rows_int4_fp16(rows)
        converted = expand_rows(packed)
        self.assertEqual(len(converted), 3 * 66)
        for i in range(3):
            src, dst = packed[i*34:(i+1)*34], converted[i*66:(i+1)*66]
            self.assertEqual(src[32:], dst[64:])
            scale = np.frombuffer(dst[64:], dtype='>f2')[0].astype(np.float32)
            actual = np.frombuffer(dst[:64], dtype=np.int8).astype(np.float32) * scale
            np.testing.assert_array_equal(actual, exporter.unpack_rows_int4_fp16(src, 1)[0])
        source = CORE.read_text()
        self.assertIn('idx[i] * 66, 66', source)
        self.assertIn('(float)(int8_t)row[d] * sc', source)
        self.assertIn('Flush subnormals to zero', source)

    def test_every_code_and_rejections(self):
        packed = bytes([i * 17 for i in range(16)] * 2) + b'\x3c\x00'
        expanded = expand_rows(packed)
        self.assertEqual(list(expanded[:4]), [248, 248, 249, 249])
        for i, byte in enumerate(packed[:32]):
            self.assertEqual(expanded[2*i], ((byte & 15) - 8) & 255)
            self.assertEqual(expanded[2*i+1], ((byte >> 4) - 8) & 255)
        for scale in (b'\x00\x00', b'\x00\x01', b'\x80\x00', b'\x7c\x00', b'\x7e\x00'):
            with self.assertRaises(ValueError):
                expand_rows(bytes(32) + scale)
        self.assertEqual(len(expand_rows(bytes([0x88])*32 + b'\x00\x01')), 66)
        for blob in (b'', bytes(33), bytes(35)):
            with self.assertRaises(ValueError):
                expand_rows(blob)


if __name__ == '__main__':
    unittest.main()
