#!/usr/bin/env python3
"""Exercise offline Q6 capture validation against the standard runner receipt."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from analyze_q6_log import analyze, expected_rows


class AnalyzeQ6LogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rom = self.root / "candidate.z64"
        self.rom.write_bytes(b"candidate ROM identity")
        self.capture = self.root / "capture.log"
        self.run_json = self.root / "run.json"
        self._write_run_json()
        self.capture.write_text(self._capture_text(), encoding="utf-8")

    def _write_run_json(self, **overrides):
        receipt = {
            "purpose": "32x512 production-Q6 candidate",
            "rom": str(self.rom),
            "rom_sha256": hashlib.sha256(self.rom.read_bytes()).hexdigest(),
            "rom_size": self.rom.stat().st_size,
            "repo_pin": {
                "schema": "tensor64-sc64-pin-v1",
                "commit": "a" * 40,
                "guard": "ok: canonical main",
                "all_modules_match": True,
            },
            "port_uri": "ftdi://test-cart",
            "session_port": "/dev/cu.test-cart",
            "started_utc": "2026-10-28T10:00:00+00:00",
            "finished_utc": "2026-10-28T10:01:00+00:00",
            "status": "complete",
            "upload": {"returncode": 0},
            "upload_flags": [],
            "pre_upload_readback": None,
            "post_upload_readback": {
                "returncode": 0,
                "byte_for_byte_match": True,
                "sha256": hashlib.sha256(self.rom.read_bytes()).hexdigest(),
            },
            "byte_for_byte_match": True,
            "teardown_reboot": True,
            "host_debug_listener": {"passive": True},
        }
        receipt.update(overrides)
        self.run_json.write_text(json.dumps(receipt), encoding="utf-8")

    @staticmethod
    def _capture_text():
        lines = [
            "T64MPQ,START,rows=32,columns=512,k_groups=8,commands_per_sample=8,"
            "scope=first_rspq_write_through_rspq_wait_after_output_dma",
        ]
        for fixture, m, schedule, trial in expected_rows():
            lines.append(
                f"T64MPQ,SAMPLE,fixture={fixture},m={m},trial={trial},"
                f"schedule={schedule},commands=8,ticks=123,errors=0,hash=0123abcd"
            )
        lines.append("T64MPQ,DONE,ok=1,samples=128,mailbox=1")
        lines.append("T64BENCH,SAVE_DMA_COMPLETE,DONE")
        return "\n".join(lines) + "\n"

    def test_standard_runner_receipt_binds_capture_and_stays_offline(self):
        result = analyze(self.capture, rom=self.rom, run_json=self.run_json)
        self.assertEqual(result["evidence"], "OFFLINE_CAPTURE_VALIDATION_ONLY")
        self.assertEqual(result["sample_count"], 128)
        self.assertEqual(result["run_repo_commit"], "a" * 40)

    def test_rejects_missing_runner_run_json(self):
        self.run_json.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            analyze(self.capture, rom=self.rom, run_json=self.run_json)

    def test_rejects_generic_or_stale_rom_receipt(self):
        self._write_run_json(rom_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "ROM path/hash/size"):
            analyze(self.capture, rom=self.rom, run_json=self.run_json)

    def test_rejects_legacy_diagnostic_without_successful_upload(self):
        self._write_run_json(upload=None)
        with self.assertRaisesRegex(ValueError, "does not confirm upload"):
            analyze(self.capture, rom=self.rom, run_json=self.run_json)

    def test_rejects_failed_or_aborted_runner_status_even_with_valid_guest_log(self):
        for status in ("failed", "aborted", "timeout"):
            with self.subTest(status=status):
                self._write_run_json(status=status)
                with self.assertRaisesRegex(ValueError, "status is not successful"):
                    analyze(self.capture, rom=self.rom, run_json=self.run_json)

    def test_requires_standard_save_dma_completion_marker(self):
        self.capture.write_text(
            self._capture_text().replace("T64BENCH,SAVE_DMA_COMPLETE,DONE\n", ""),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "one START and one successful DONE"):
            analyze(self.capture, rom=self.rom, run_json=self.run_json)


if __name__ == "__main__":
    unittest.main()
