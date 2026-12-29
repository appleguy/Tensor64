import unittest

from q6_trailers import half_to_units, try_fixed_in_place, units_to_half


class FixedTrailers(unittest.TestCase):

    def test_all_words(self):
        eligible = 0
        for word in range(65536):
            units = half_to_units(word)
            if units is not None:
                eligible += 1
                self.assertEqual(units_to_half(units), word)
        self.assertEqual(eligible, 12288)
        self.assertIsNone(half_to_units(0x8000))
        self.assertIsNone(half_to_units(0x1800))
        self.assertEqual(half_to_units(0x9800), -32768)
        with self.assertRaises(ValueError):
            units_to_half(2049)

    def test_complete_band_or_no_change(self):
        band = bytearray(65520)
        band[0] = 123
        band[1664:1666] = b"\x84\x00"
        band[-2:] = b"\x80\x00"
        before = bytes(band)
        self.assertFalse(try_fixed_in_place(band))
        self.assertEqual(band, before)
        band[-2:] = b"\x98\x00"
        self.assertTrue(try_fixed_in_place(band))
        self.assertEqual(band[0], 123)
        self.assertEqual(band[1664:1666], b"\xfc\x00")
        self.assertEqual(band[-2:], b"\x80\x00")


if __name__ == "__main__":
    unittest.main()
