#!/usr/bin/env python3
"""Synthetic tests for non-destructive zstd-19 capture proof."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

spec=importlib.util.spec_from_file_location("archive_pilot",Path(__file__).with_name("archive_pilot.py"))
archive=importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.source=self.base/"capture"
        self.source.mkdir()
        rom=b"synthetic rom bytes"*100
        (self.source/"rom.z64").write_bytes(rom)
        (self.source/"telemetry.sav").write_bytes(bytes(range(256)))
        metadata={"capture_state":"archived","artifacts":{"rom":{"sha256":hashlib.sha256(rom).hexdigest()}}}
        (self.source/"metadata.json").write_text(json.dumps(metadata))
        self.target=self.base/"archive"

    def test_roundtrip_and_no_source_mutation(self):
        before=archive.index_tree(self.source)
        result=archive.pilot(self.source,self.target,"physical/sc64/synthetic")
        self.assertTrue(result["restore_sha256_verified"])
        self.assertEqual(archive.index_tree(self.source),before)
        self.assertEqual(archive.index_tree(self.target/"restored"),before)
        self.assertEqual(result["file_count"],3)

    def test_incomplete_refused_before_write(self):
        (self.source/"metadata.json").write_text(json.dumps({"capture_state":"running"}))
        with self.assertRaises(ValueError):
            archive.pilot(self.source,self.target,"physical/synthetic")
        self.assertFalse(self.target.exists())

    def test_symlink_refused_before_write(self):
        (self.source/"link").symlink_to("rom.z64")
        with self.assertRaises(ValueError):
            archive.pilot(self.source,self.target,"physical/synthetic")
        self.assertFalse(self.target.exists())

    def test_existing_target_refused(self):
        self.target.mkdir()
        with self.assertRaises(FileExistsError):
            archive.pilot(self.source,self.target,"physical/synthetic")

    def test_metadata_mismatch_refused(self):
        m=json.loads((self.source/"metadata.json").read_text())
        m["artifacts"]["rom"]["sha256"]="0"*64
        (self.source/"metadata.json").write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            archive.pilot(self.source,self.target,"physical/synthetic")
        self.assertFalse(self.target.exists())

if __name__=="__main__":
    unittest.main()
