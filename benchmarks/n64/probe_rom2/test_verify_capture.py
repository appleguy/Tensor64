#!/usr/bin/env python3
"""Strict verifier tests for the preregistered ROM 2 capture schema."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest

import make_manifest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("verify_capture", HERE / "verify_capture.py")
verify_capture = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(verify_capture)
MANIFEST = json.loads((HERE / "run_manifest.json").read_text(encoding="utf-8"))


def fixture(*, drop_record: bool = False, bad_crc: bool = False,
            bad_pi_crc: bool = False, no_overlap: bool = False) -> bytes:
    pi_crc = MANIFEST["pi_stream"]["expected_dma_crc32"]
    lines = ["META,kind=probe_rom2,schema=1,ticks_per_second=46875000,pi_timing=5/5/15/1"]
    for case in MANIFEST["cases"]:
        tag = {"SP_DMA": "SP_DMA", "CACHE": "CACHE", "CPU_GEMV": "CPU"}[case["family"]]
        concurrent = case["settings"]["condition"] == "pi_pwd5"
        for sample in range(MANIFEST["repetitions"]["measured_per_case"]):
            if drop_record and case["id"] == 0 and sample == 0:
                continue
            result_crc = case["expected_result_crc32"]
            if bad_crc and case["id"] == 0 and sample == 0:
                result_crc = "00000000"
            row_pi_crc = pi_crc
            if bad_pi_crc and concurrent and sample == 0:
                row_pi_crc = "00000000"
            overlap = int(concurrent and not no_overlap)
            line = (
                f"{tag},{case['id']},{sample},00000001,00000001,00000002,00000010,"
                f"{'00000020' if concurrent else '00000000'},{result_crc},"
                f"{row_pi_crc if concurrent else '00000000'},1,{overlap}"
            )
            lines.append(line)
    lines.extend(["STATUS,probe_rom2,passed", "T64BENCH,PROBE_ROM2_DONE,1"])
    return ("\n".join(lines) + "\n").encode()


class ProbeRom2VerifierTests(unittest.TestCase):
    def test_pi_crc_uses_aligned_window_from_linked_asset_address(self):
        asset = make_manifest.make_pi_payload()
        base = 0x10031BC0
        self.assertEqual(make_manifest.pi_source_offset(base), 0xE440)
        self.assertEqual(make_manifest.pi_payload_crc(asset, base), 0xF25128B8)

    def test_complete_capture(self):
        result = verify_capture.verify_payload(fixture(), MANIFEST)
        self.assertEqual(result["records"], MANIFEST["record_count"])
        self.assertGreater(result["pi_overlap_records"], 0)

    def test_missing_record_rejected(self):
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            verify_capture.verify_payload(fixture(drop_record=True), MANIFEST)

    def test_bad_exact_crc_rejected(self):
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            verify_capture.verify_payload(fixture(bad_crc=True), MANIFEST)

    def test_pi_crc_must_match_linked_asset_window(self):
        with self.assertRaisesRegex(ValueError, "PI payload CRC/completion"):
            verify_capture.verify_payload(fixture(bad_pi_crc=True), MANIFEST)

    def test_physical_overlap_required_but_functional_can_report_emulator_timing(self):
        payload = fixture(no_overlap=True)
        with self.assertRaisesRegex(ValueError, "not active"):
            verify_capture.verify_payload(payload, MANIFEST, "physical")
        self.assertEqual(
            verify_capture.verify_payload(payload, MANIFEST, "functional")["records"],
            MANIFEST["record_count"],
        )


if __name__ == "__main__":
    unittest.main()
