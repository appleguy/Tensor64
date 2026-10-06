#!/usr/bin/env python3
"""Unit tests for SC64 capture completeness classification."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sc64_capture_status import (classify_extractor, classify_raw_sram,
                                 extraction_is_validated,
                                 rom_build_ids_from_bytes,
                                 rom_build_ids_from_telemetry,
                                 rom_telemetry_association)


class CaptureStatusTests(unittest.TestCase):
    def test_raw_sram_size_classification(self) -> None:
        self.assertEqual(classify_raw_sram(None), "missing")
        self.assertEqual(classify_raw_sram(32768), "exact")
        self.assertEqual(classify_raw_sram(12), "truncated")
        self.assertEqual(classify_raw_sram(32769), "oversized")

    def test_extractor_distinguishes_complete_from_valid_partial(self) -> None:
        self.assertEqual(
            classify_extractor(0, "validated T64HW02 complete: bytes=100"),
            "validated-complete",
        )
        self.assertEqual(
            classify_extractor(0, "validated T64HW02 partial checkpoint (PART): bytes=100"),
            "validated-partial",
        )
        self.assertEqual(
            classify_extractor(0, "validated T64HW02 partial checkpoint (RUN!): bytes=100"),
            "validated-partial",
        )

    def test_salvage_and_errors_remain_distinct(self) -> None:
        self.assertEqual(classify_extractor(None), "not-run")
        self.assertEqual(classify_extractor(3, "salvage-only"), "salvage-only")
        self.assertEqual(classify_extractor(2, "usage error"), "extractor-error-2")
        self.assertEqual(classify_extractor(0, "other validated output"), "validated-unknown")

    def test_only_recognized_extractor_outcomes_are_validated(self) -> None:
        self.assertTrue(extraction_is_validated("validated-complete"))
        self.assertTrue(extraction_is_validated("validated-partial"))
        self.assertFalse(extraction_is_validated("validated-unknown"))
        self.assertFalse(extraction_is_validated("salvage-only"))
        self.assertFalse(extraction_is_validated("extractor-error-2"))

    def test_rom_binding_is_explicitly_unverified_without_ids(self) -> None:
        supplied = rom_telemetry_association(True)
        self.assertTrue(supplied["rom_supplied"])
        self.assertFalse(supplied["verified"])
        self.assertEqual(supplied["status"], "user-supplied-unverified")
        self.assertIn("matching embedded ROM build ID", supplied["note"])

        missing = rom_telemetry_association(False)
        self.assertEqual(missing["status"], "not-supplied")
        self.assertFalse(missing["verified"])

    def test_rom_build_id_detection_and_verified_binding(self) -> None:
        build_id = "t64rom1:0123456789abcdef01234567"
        self.assertEqual(
            rom_build_ids_from_bytes(b"prefix\x00" + build_id.encode() + b"\x00suffix"),
            {build_id},
        )
        self.assertEqual(
            rom_build_ids_from_telemetry(
                f"META,rom_build_id={build_id}\nSTATUS,x,passed\n"
            ),
            {build_id},
        )
        association = rom_telemetry_association(
            True,
            rom_build_ids={build_id},
            telemetry_build_ids={build_id},
        )
        self.assertTrue(association["verified"])
        self.assertEqual(association["status"], "verified")
        self.assertEqual(association["rom_build_id"], build_id)

    def test_rom_build_id_mismatch_is_not_verified(self) -> None:
        association = rom_telemetry_association(
            True,
            rom_build_ids={"t64rom1:0123456789abcdef01234567"},
            telemetry_build_ids={"t64rom1:89abcdef0123456701234567"},
        )
        self.assertFalse(association["verified"])
        self.assertEqual(association["status"], "build-id-mismatch")

    def test_ambiguous_build_ids_are_not_verified(self) -> None:
        association = rom_telemetry_association(
            True,
            rom_build_ids={
                "t64rom1:0123456789abcdef01234567",
                "t64rom1:89abcdef0123456701234567",
            },
            telemetry_build_ids={"t64rom1:0123456789abcdef01234567"},
        )
        self.assertFalse(association["verified"])
        self.assertEqual(association["status"], "build-id-ambiguous")



if __name__ == "__main__":
    unittest.main()
