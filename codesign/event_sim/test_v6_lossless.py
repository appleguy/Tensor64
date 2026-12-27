"""Check the reversible Q8_0 transform, frame fallback and transfer accounting."""

import random
import unittest

from codesign.event_sim import v6_lossless as study


class LosslessTests(unittest.TestCase):
    def test_planes_preserve_special_scale_bits_and_signed_codes(self):
        raw = b"".join(bytes((low, high)) + bytes(range(224, 256))
                       for low, high in [(0, 0), (0, 128), (1, 0), (255, 255), (0, 124)])
        self.assertEqual(study.join_planes(b"".join(study.planes(raw))), raw)
        with self.assertRaises(ValueError):
            study.planes(raw[:-1])

    def test_independent_compressed_and_raw_frames(self):
        random_page = random.Random(20261227).randbytes(study.PAGE)
        raw = bytes(study.PAGE) + random_page + b"tail"
        encoded = study.encode(raw)
        size, table, offsets, frames = study.index(encoded)
        self.assertEqual(size, len(raw))
        self.assertEqual(table, 32)
        self.assertEqual([is_raw for _, _, is_raw in frames], [False, True, True])
        self.assertEqual(offsets[2] - offsets[1], study.PAGE + study.PI_ALIGN)
        self.assertEqual(study.decode(encoded), raw)
        with self.assertRaises(ValueError):
            study.decode(encoded[:-1])

    def test_rounding_and_header(self):
        self.assertEqual(study.traffic([512, 520], 24), {
            "pi_bytes": 1056, "sd_bytes": 2048, "cart_extent_bytes": study.PAGE,
        })
        self.assertEqual(study.traffic([study.PAGE], 0), {
            "pi_bytes": study.PAGE, "sd_bytes": study.PAGE, "cart_extent_bytes": study.PAGE,
        })
        self.assertEqual(study.pi_bursts([study.PAGE]), 2)
        self.assertEqual(study.pi_bursts([8, study.PAGE]), 4)

    def test_profile_uses_unchanged_bytes_and_probability_model(self):
        data = b"\x11\x7e" + b"\x80" * 32
        report = study.profile([data * 64, data * 64])
        self.assertEqual(report["entropy_bytes"], 0)
        self.assertEqual(report["native"]["pi_bytes"], 128 * study.BLOCK)
        self.assertGreater(report["split_planes"]["pi_bytes"], 0)
        self.assertLess(report["split_planes"]["pi_bytes"], report["native"]["pi_bytes"])


if __name__ == "__main__":
    unittest.main()

# Author · Codex GPT-6 · 01a2b940-b277-7f71-b448-cd0915ad0de2 · trial-dlq.12.45.11.11
