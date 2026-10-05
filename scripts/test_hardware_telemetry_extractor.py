#!/usr/bin/env python3
"""Synthetic CRC-correct fixtures for SRAM trailer parsing and salvage."""

from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zlib


ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR_PATH = ROOT / "benchmarks/n64/extract_hardware_telemetry.py"
SPEC = importlib.util.spec_from_file_location("t64_hw_extractor", EXTRACTOR_PATH)
assert SPEC and SPEC.loader
EXTRACTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXTRACTOR)


def crash2_record() -> bytes:
    record = bytearray(EXTRACTOR.CRASH2_SIZE)
    record[:8] = EXTRACTOR.CRASH2_MAGIC
    struct.pack_into(
        ">13I", record, 8,
        2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 544,
    )
    registers = [0] * 70
    registers[29] = 0x80301230
    registers[31] = 0x80045678
    registers[34] = 0x1234
    registers[35] = 0x5678
    registers[36] = 0x8000ABCD
    registers[37] = 0x9ABC
    struct.pack_into(">32Q2Q4I32Q", record, 60, *registers)
    struct.pack_into(">I", record, 604, zlib.crc32(record[:604]) & 0xFFFFFFFF)
    return bytes(record)


def crash1_record() -> bytes:
    record = bytearray(EXTRACTOR.LIVE_SIZE)
    record[:8] = EXTRACTOR.CRASH1_MAGIC
    words = [1, 2, 0x80001000, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    struct.pack_into(">13I", record, 8, *words)
    struct.pack_into(">I", record, 60, zlib.crc32(record[:60]) & 0xFFFFFFFF)
    return bytes(record)


def live_record() -> bytes:
    record = bytearray(EXTRACTOR.LIVE_SIZE)
    record[:8] = EXTRACTOR.LIVE_MAGIC
    struct.pack_into(">8I", record, 8, 23, 20, 4, 32, 1, 456, 12, 0)
    struct.pack_into(">I", record, 40, zlib.crc32(record[:40]) & 0xFFFFFFFF)
    return bytes(record)


def recovery_record() -> bytes:
    record = bytearray(EXTRACTOR.RECOVERY_SIZE)
    record[:7] = EXTRACTOR.RECOVERY_MAGIC
    struct.pack_into(">5I", record, 8, 1, 1, 0x13579BDF, 3, 789)
    struct.pack_into(">I", record, 60, zlib.crc32(record[:60]) & 0xFFFFFFFF)
    return bytes(record)


def journal_record() -> bytes:
    record = bytearray(EXTRACTOR.JOURNAL_SIZE)
    record[:4] = EXTRACTOR.JOURNAL_MAGIC
    struct.pack_into(">10I", record, 4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    struct.pack_into(">I", record, 44, zlib.crc32(record[:44]) & 0xFFFFFFFF)
    return bytes(record)


def telemetry_image(payload: bytes, reserved: int) -> bytes:
    image = bytearray(EXTRACTOR.IMAGE_SIZE)
    image[:8] = EXTRACTOR.MAGIC
    struct.pack_into(
        ">6I", image, 8, len(payload), zlib.crc32(payload) & 0xFFFFFFFF,
        EXTRACTOR.RUN, 1, 46_875_000, reserved,
    )
    image[EXTRACTOR.HEADER_SIZE:EXTRACTOR.HEADER_SIZE + len(payload)] = payload
    return bytes(image)


def trailer_image(*, old_head_journal: bool = False) -> bytes:
    image = bytearray(EXTRACTOR.IMAGE_SIZE)
    image[EXTRACTOR.CRASH2_OFFSET:EXTRACTOR.CRASH2_OFFSET + EXTRACTOR.CRASH2_SIZE] = crash2_record()
    image[EXTRACTOR.RECOVERY_OFFSET:EXTRACTOR.RECOVERY_OFFSET + EXTRACTOR.RECOVERY_SIZE] = recovery_record()
    image[EXTRACTOR.JOURNAL_OFFSET:EXTRACTOR.JOURNAL_OFFSET + EXTRACTOR.JOURNAL_SIZE] = journal_record()
    image[EXTRACTOR.LIVE_OFFSET:EXTRACTOR.LIVE_OFFSET + EXTRACTOR.LIVE_SIZE] = live_record()
    if old_head_journal:
        image[:EXTRACTOR.JOURNAL_SIZE] = journal_record()
    return bytes(image)


class TelemetryExtractorTests(unittest.TestCase):
    def run_main(self, image: bytes, *options: str):
        with tempfile.TemporaryDirectory(prefix="t64-sram-test-") as directory:
            source = Path(directory) / "telemetry.sav"
            payload_path = Path(directory) / "payload.txt"
            source.write_bytes(image)
            stdout = io.StringIO()
            stderr = io.StringIO()
            argv = [str(EXTRACTOR_PATH), str(source), "-o", str(payload_path), *options]
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    result = EXTRACTOR.main()
                except SystemExit as exc:
                    result = int(exc.code)
            return result, stdout.getvalue(), stderr.getvalue()

    def test_crash_v2_crc_and_register_frame(self):
        image = trailer_image()
        capsule = EXTRACTOR.parse_crash_capsule(image)
        self.assertEqual(capsule["version"], 2)
        self.assertEqual(capsule["epc"], 0x8000ABCD)
        self.assertEqual(capsule["gpr"][29], 0x80301230)

        broken = bytearray(image)
        broken[EXTRACTOR.CRASH2_OFFSET + 100] ^= 0x01
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            EXTRACTOR.parse_crash_capsule(bytes(broken))

    def test_legacy_crash_v1_crc(self):
        image = bytearray(EXTRACTOR.IMAGE_SIZE)
        image[EXTRACTOR.LIVE_OFFSET:] = crash1_record()
        capsule = EXTRACTOR.parse_crash_capsule(bytes(image))
        self.assertEqual(capsule["version"], 1)
        self.assertEqual(capsule["epc"], 0x80001000)

    def test_recovery_journal_and_live_crc(self):
        image = trailer_image()
        self.assertEqual(EXTRACTOR.parse_recovery_control(image)["fingerprint"], 0x13579BDF)
        self.assertEqual(EXTRACTOR.parse_probe_journal(image)["sequence"], 2)
        self.assertEqual(EXTRACTOR.parse_live_checkpoint(image)["sequence"], 23)

        broken = bytearray(image)
        broken[EXTRACTOR.RECOVERY_OFFSET + 28] ^= 0x01
        with self.assertRaisesRegex(ValueError, "recovery-control CRC mismatch"):
            EXTRACTOR.parse_recovery_control(bytes(broken))

    def test_invalid_header_salvages_each_valid_trailer_without_validating_payload(self):
        result, stdout, stderr = self.run_main(trailer_image())
        self.assertEqual(result, 3)
        self.assertEqual(stdout, "")
        self.assertIn("salvage-only:", stderr)
        self.assertIn("crash capsule:", stderr)
        self.assertIn("live checkpoint:", stderr)
        self.assertIn("recovery control:", stderr)
        self.assertIn("probe journal:", stderr)
        self.assertNotIn("validated T64HW02", stderr)

    def test_legacy_offset_zero_t6rj_is_reported_as_salvage_only(self):
        result, _, stderr = self.run_main(trailer_image(old_head_journal=True))
        self.assertEqual(result, 3)
        self.assertIn("legacy offset-zero probe journal:", stderr)
        self.assertIn("live checkpoint:", stderr)

    def test_corrupt_one_trailer_does_not_hide_other_valid_evidence(self):
        image = bytearray(trailer_image())
        image[EXTRACTOR.JOURNAL_OFFSET + 12] ^= 0x80
        lines, found = EXTRACTOR.salvage_trailer(bytes(image))
        self.assertTrue(found)
        self.assertTrue(any("invalid probe journal:" in line for line in lines))
        self.assertTrue(any("live checkpoint:" in line for line in lines))

    def test_legacy_payload_boundary_and_new_trailer_boundary(self):
        payload_bytes = EXTRACTOR.JOURNAL_OFFSET - EXTRACTOR.HEADER_SIZE + 1
        payload = b"NOTE," + b"x" * (payload_bytes - 6) + b"\n"

        old_result, _, old_err = self.run_main(
            telemetry_image(payload, reserved=0), "--allow-partial"
        )
        self.assertEqual(old_result, 0, old_err)

        new_result, _, new_err = self.run_main(
            telemetry_image(payload, reserved=2), "--allow-partial"
        )
        self.assertEqual(new_result, 2)
        self.assertIn("overlaps the reserved telemetry trailer", new_err)


if __name__ == "__main__":
    unittest.main()
