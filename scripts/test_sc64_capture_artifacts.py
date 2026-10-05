#!/usr/bin/env python3
"""Unit tests for durable ROM/ELF copies in SC64 capture bundles."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sc64_capture import ROOT, preflight_capture_tools, resolve_command_path, retain_artifact, write_process


class CaptureToolPreflightTests(unittest.TestCase):
    def test_relative_command_path_is_resolved_against_repo_root(self) -> None:
        self.assertEqual(
            resolve_command_path(Path("scripts/sc64_capture.py")),
            (ROOT / "scripts/sc64_capture.py").resolve(),
        )

    def test_preflight_rejects_missing_deployer_before_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            extractor = Path(temp) / "extractor.py"
            extractor.write_text("# fixture\n")
            with self.assertRaisesRegex(RuntimeError, "deployer is not a regular file"):
                preflight_capture_tools(Path(temp) / "missing", extractor)

    def test_preflight_requires_executable_deployer_and_readable_extractor(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            deployer = root / "deployer"
            extractor = root / "extractor.py"
            deployer.write_text("#!/bin/sh\n")
            extractor.write_text("# fixture\n")
            deployer.chmod(0o644)
            with self.assertRaisesRegex(RuntimeError, "deployer is not executable"):
                preflight_capture_tools(deployer, extractor)

            deployer.chmod(0o755)
            resolved_deployer, resolved_extractor = preflight_capture_tools(
                deployer, extractor
            )
            self.assertEqual(resolved_deployer, deployer.resolve())
            self.assertEqual(resolved_extractor, extractor.resolve())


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
