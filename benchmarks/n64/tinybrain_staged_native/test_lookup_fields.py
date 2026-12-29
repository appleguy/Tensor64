"""Packed lookup boundaries for the V8 model adapter."""
import json
import os
import unittest
from unittest.mock import patch

from planned_resident_build import check_band
from generate_v8_lookup import band_fields, band_key, generate
from mixed_build import CHECKED_HASH, LOOKUP_HASH, deployed_lookup, stream_hash
from packed_layout import ROOT, deployed_manifest, manifest


class LookupFields(unittest.TestCase):
    def test_local_image_matches_both_linked_headers(self):
        image = json.loads(deployed_manifest())
        self.assertEqual(len(image["extents"]), 8756 + 38)
        last = image["extents"][-1]
        self.assertEqual(last["offset"] + last["padded_bytes"], 480042 * 512)
        with patch.dict(os.environ, {"T64_V8_LOOKUP": ""}):
            for checked, digest in ((False, LOOKUP_HASH), (True, CHECKED_HASH)):
                header = deployed_lookup(checked=checked)
                self.assertEqual(stream_hash(header.encode()), digest)

    def test_local_image_rejects_stale_or_displaced_raw_data(self):
        description = json.loads((ROOT / "description_v8.json").read_text())
        raw = json.loads((ROOT / "raw_layout.json").read_text())
        with self.assertRaisesRegex(ValueError, "different images"):
            manifest(description, dict(raw, image="other"))
        raw["raw"]["attn_norm"]["sectors"][0] += 1
        with self.assertRaises(ValueError):
            generate(manifest(description, raw))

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
