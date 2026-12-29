"""Packed lookup boundaries for the V8 model adapter."""
import unittest

from planned_resident_build import check_band
from generate_v8_lookup import band_fields, band_key


class LookupFields(unittest.TestCase):
    def test_fields(self):
        for fields in ((0, 0, 0, 31928), (0, 0, 0, (1 << 20) - 1),
                       (0, 5, 1, 0), (11, 7, 23, 704), (255, 15, 255, 4095)):
            self.assertEqual(band_fields(band_key(*fields)), fields)

    def test_no_field_spill(self):
        for fields in ((0, 5, 0, 4096), (0, 7, 1, 4160), (0, 5, 256, 0),
                       (0, 16, 1, 0), (256, 1, 0, 0), (0, 0, 1, 0),
                       (0, 0, 0, 1 << 20), (0, 5, 0, -1), (0, 5, 0, True)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                band_key(*fields)
        for key in (-1, 1 << 32, 1 << 24):
            with self.assertRaises(ValueError):
                band_fields(key)

    def test_control_rejects_alias_before_lookup(self):
        with self.assertRaisesRegex(ValueError, "role 5 row 4096"):
            check_band({}, 0, 0, "gate", 4096, {}, None)


if __name__ == "__main__":
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
