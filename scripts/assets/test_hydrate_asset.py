#!/usr/bin/env python3
"""Synthetic tests for verified, Mac-hosted read-through asset hydration."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import archive_pilot
import private_catalog
import hydrate_asset

class HydrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="t64-hydrate-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.src=self.root/"capture"
        self.src.mkdir()
        rom=b"TEST ROM CONTENT"*100
        (self.src/"rom.z64").write_bytes(rom)
        (self.src/"telemetry.sav").write_bytes(bytes(range(200)))
        (self.src/"metadata.json").write_text(json.dumps({
            "capture_state":"archived",
            "artifacts":{"rom":{"sha256":hashlib.sha256(rom).hexdigest()}}}))
        self.original=archive_pilot.index_tree(self.src)
        pilot=self.root/"pilot"
        archive_pilot.pilot(self.src,pilot,"physical/sc64/hydration-test")
        self.store=self.root/"private-store"
        private_catalog.init(self.store)
        self.pub=private_catalog.ingest(self.store,pilot,1)

    def get(self,**kwargs):
        return hydrate_asset.hydrate(self.store,"physical/sc64/hydration-test",1,**kwargs)

    def test_real_decompression_and_cache_hit(self):
        a=self.get()
        self.assertFalse(a["cache_hit"])
        self.assertEqual(archive_pilot.index_tree(Path(a["path"])),self.original)
        b=self.get()
        self.assertTrue(b["cache_hit"])
        self.assertEqual(a["path"],b["path"])

    def test_bad_cache_refuses_unsafe_replacement(self):
        a=self.get()
        (Path(a["path"])/"telemetry.sav").write_bytes(b"corrupted")
        with self.assertRaises(ValueError):self.get()
        self.assertEqual((Path(a["path"])/"telemetry.sav").read_bytes(),b"corrupted")

    def test_corrupt_content_addressed_object_denied(self):
        p=Path(self.pub["object_path"])
        p.write_bytes(b"corrupt object")
        with self.assertRaises(ValueError):self.get()

    def test_unknown_revision(self):
        with self.assertRaises(FileNotFoundError):
            hydrate_asset.hydrate(self.store,"physical/sc64/hydration-test",2)

    def test_small_quota_fails_closed(self):
        with self.assertRaises(ValueError):self.get(quota_bytes=1)

    def test_unsafe_manifest_path_rejected(self):
        with self.assertRaises(ValueError):
            hydrate_asset.inspect_manifest({"../escape":{"bytes":1,"sha256":"0"*64,"mode":420}})

if __name__=="__main__":
    unittest.main()
