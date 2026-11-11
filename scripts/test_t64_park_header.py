import unittest
from t64_park_header import MAGIC, WIDTHS, patch_park_header


class ParkHeaderTest(unittest.TestCase):
    def test_fields_are_terminated_bounded_and_template_unchanged(self):
        template = b"rom" + MAGIC + bytes(sum(WIDTHS)) + b"end"
        image = patch_park_header(template, "2026-11-11 12:34", "a" * 30, "12345678", "CRASH")
        self.assertEqual(len(image), len(template))
        self.assertEqual(image[-3:], b"end")
        fields = image[3 + len(MAGIC):-3]
        self.assertEqual(fields[:16], b"2026-11-11 12:3\0")
        self.assertEqual(fields[16:32], b"a" * 15 + b"\0")
        self.assertEqual(fields[32:41], b"12345678\0")
        self.assertEqual(fields[41:], b"CRASH\0\0\0\0")
        self.assertEqual(template[3 + len(MAGIC):-3], bytes(sum(WIDTHS)))

    def test_invalid_header_or_result_rejected(self):
        for image in (b"", MAGIC, MAGIC + bytes(sum(WIDTHS)) + MAGIC):
            with self.assertRaises(ValueError):
                patch_park_header(image, "", "", "", "OK")
        with self.assertRaises(ValueError):
            patch_park_header(MAGIC + bytes(sum(WIDTHS)), "", "", "", "SUCCESS")


if __name__ == "__main__":
    unittest.main()
