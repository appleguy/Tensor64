#!/usr/bin/env python3
"""Unit tests for durable ROM/ELF copies in SC64 capture bundles."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sc64_capture import retain_artifact, write_process


class RetainArtifactTests(unittest.TestCase):
    def test_copies_artifact_and_records_matching_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "build" / "candidate.z64"
            output = root / "capture"
            source.parent.mkdir()
            output.mkdir()
            payload = b"ROM fixture\x80\x37\x12\x40"
            source.write_bytes(payload)

            record = retain_artifact("rom", source, output)

            retained = output / "rom.z64"
            expected_hash = hashlib.sha256(payload).hexdigest()
            self.assertEqual(retained.read_bytes(), payload)
            self.assertEqual(record["path"], str(source.resolve()))
            self.assertEqual(record["retained_path"], "rom.z64")
            self.assertEqual(record["size"], len(payload))
            self.assertEqual(record["retained_size"], len(payload))
            self.assertEqual(record["sha256"], expected_hash)
            self.assertEqual(record["retained_sha256"], expected_hash)

    def test_missing_artifact_is_recorded_without_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "capture"
            output.mkdir()

            record = retain_artifact("elf", root / "missing.elf", output)

            self.assertFalse(record["exists"])
            self.assertIsNone(record["retained_path"])
            self.assertEqual(list(output.iterdir()), [])


    def test_process_log_shell_quotes_arguments_with_spaces(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / "process.txt"
            cp = subprocess.CompletedProcess(
                ["/path with spaces/tool", "--label", "hello world"],
                0,
                stdout="ok\n",
                stderr="",
            )

            write_process(log, cp)

            first = log.read_text().splitlines()[0]
            self.assertEqual(
                first,
                "$ '/path with spaces/tool' --label 'hello world'",
            )

    def test_directory_is_not_recorded_as_retained_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "candidate.elf"
            output = root / "capture"
            source.mkdir()
            output.mkdir()

            record = retain_artifact("elf", source, output)

            self.assertTrue(record["exists"])
            self.assertEqual(record["error"], "not_a_regular_file")
            self.assertIsNone(record["retained_path"])
            self.assertEqual(list(output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
