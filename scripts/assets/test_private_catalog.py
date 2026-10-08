#!/usr/bin/env python3
"""Synthetic private-catalog tests; no GitHub or original physical captures."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import archive_pilot
import private_catalog as cat

class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="tensor64-catalog-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.source=self.root/"source"
        self.source.mkdir()
        import hashlib
        rom=b"SYNTHETIC ROM"*150
        (self.source/"rom.z64").write_bytes(rom)
        (self.source/"metadata.json").write_text(json.dumps({
            "capture_state":"archived",
            "artifacts":{"rom":{"sha256":hashlib.sha256(rom).hexdigest()}}}))
        (self.source/"telemetry.sav").write_bytes(bytes(range(64)))
        self.pilot=self.root/"pilot"
        archive_pilot.pilot(self.source,self.pilot,"physical/sc64/unit-test")
        self.store=self.root/"store"
        cat.init(self.store)

    def test_git_metadata_local_and_object_immutable(self):
        r=cat.ingest(self.store,self.pilot,1)
        self.assertEqual(r["catalog_git_remote"],"")
        self.assertTrue(Path(r["object_path"]).is_file())
        report=cat.audit(self.store)
        self.assertEqual(len(report["records"]),1)
        self.assertTrue(report["records"][0]["tracked"])
        self.assertTrue(report["records"][0]["blob_verified"])
        self.assertFalse(report["catalog_dirty"])

    def test_revision_number_and_dedup(self):
        a=cat.ingest(self.store,self.pilot,1)
        b=cat.ingest(self.store,self.pilot,2)
        self.assertEqual(a["object_path"],b["object_path"])
        self.assertEqual(len(cat.audit(self.store)["records"]),2)

    def test_existing_revision_refused(self):
        cat.ingest(self.store,self.pilot,1)
        with self.assertRaises(FileExistsError):
            cat.ingest(self.store,self.pilot,1)

    def test_corrupt_pilot_refused(self):
        p=self.pilot/"payload.tar.zst"
        p.write_bytes(p.read_bytes()[:-8]+b"corrupt!!")
        with self.assertRaises(ValueError):
            cat.ingest(self.store,self.pilot,1)
        self.assertEqual(len(cat.audit(self.store)["records"]),0)

    def test_corrupt_object_detected(self):
        record=cat.ingest(self.store,self.pilot,1)
        Path(record["object_path"]).write_bytes(b"corrupted")
        self.assertFalse(cat.audit(self.store)["records"][0]["blob_verified"])

    def test_remote_refused(self):
        subprocess.run(["git","remote","add","origin","https://example.invalid/no-send"],
                       cwd=self.store/"catalog",check=True)
        with self.assertRaises(RuntimeError):
            cat.ingest(self.store,self.pilot,1)

if __name__=="__main__":
    unittest.main()
