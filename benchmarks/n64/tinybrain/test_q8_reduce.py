"""Tests for the Q8_0 tied-head scale inventory and reducer comparison."""

from collections import Counter
import io
import struct
import unittest

from benchmarks.n64.rsp_weight_format_bench import export_q8_band
from benchmarks.n64.tinybrain import q8_scale_profile


class ScaleProfile(unittest.TestCase):
    def test_all_bit_patterns(self):
        counts = q8_scale_profile.classify(Counter(range(65536)))
        self.assertEqual(counts, dict(scales=65536, distinct_patterns=65536,
                                      zero=2, subnormal=2046, normal=61440,
                                      nonfinite=2048, negative_sign=32768,
                                      power_of_two=80))

    def test_actual_fixture_is_dyadic(self):
        fixture = export_q8_band.synthetic_q8_0()
        hist = Counter(h for h, in q8_scale_profile.BLOCK.iter_unpack(fixture))
        counts = q8_scale_profile.classify(hist)
        self.assertEqual(counts["normal"], 3072)
        self.assertEqual(counts["power_of_two"], 3072)
        self.assertEqual(counts["distinct_patterns"], 4)
        self.assertEqual(counts["negative_sign"], 0)

    def test_normal_positive_decode(self):
        for h in range(0x400, 0x7c00):
            (value,) = struct.unpack("<e", struct.pack("<H", h))
            (bits,) = struct.unpack("<I", struct.pack("<f", value))
            self.assertEqual((h << 13) + 0x38000000, bits, hex(h))

    def test_reject_wrong_model(self):
        with self.assertRaises(ValueError):
            q8_scale_profile.profile(io.BytesIO(b"GGUF"))
