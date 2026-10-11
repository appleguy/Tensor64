"""Synthetic deterministic-page and perceptual-hash regression cases."""
import tempfile
from pathlib import Path
import unittest
from PIL import Image

from retro_ocr_scan_quality import pages_for_issue, bit_hash, ham_hex, page_stats


class ScanQualityTests(unittest.TestCase):
    def test_pages_deterministic(self):
        self.assertEqual(pages_for_issue(101, 3), [1,51,101])
        self.assertEqual(pages_for_issue(2, 5), [1,2])
        with self.assertRaises(ValueError):
            pages_for_issue(0)
        with self.assertRaises(ValueError):
            pages_for_issue(1501)

    def test_dhash_identity(self):
        a=Image.new("L",(90,80),0)
        b=Image.new("L",(90,80),255)
        self.assertEqual(ham_hex(bit_hash(a),bit_hash(a)),0)
        self.assertEqual(ham_hex("ffffffffffffffff","0000000000000000"),64)

    def test_image_stats(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"sample.png"
            im=Image.new("RGB",(192,256),"white")
            im.save(p)
            result=page_stats(p)
            self.assertEqual(result["source_image_geometry_px"],[192,256])
            self.assertEqual(result["gray_entropy_bits"],0.0)
            self.assertEqual(result["gray_stddev"],0.0)

    def test_geometry_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"narrow.png"
            Image.new("RGB",(10,100),"red").save(p)
            with self.assertRaises(ValueError):
                page_stats(p)


if __name__ == "__main__":
    unittest.main()
