#!/usr/bin/env python3
"""Offline checks for owner persona canon and raw magazine safety."""
from __future__ import annotations
import hashlib,json,pathlib,tempfile,unittest
import acquire_raw_magazines as raw

ROOT=pathlib.Path(__file__).resolve().parents[1]

class PersonaOwnerRequirementTests(unittest.TestCase):
    def test_canonical_ultra_female(self):
        bible=(ROOT/"persona/ultra/ULTRA_PERSONA_BIBLE.md").read_text()
        contract=(ROOT/"persona/ultra/DATA_CONTRACT.md").read_text()
        prompts=(ROOT/"persona/ultra/EXTERNAL_GENERATION_PROMPTS.md").read_text()
        owner=(ROOT/"docs/USER_REQUIREMENTS.md").read_text()
        for text in (bible,contract,prompts,owner):
            self.assertIn("female",text.lower())
            self.assertIn("she/her",text.lower())
            self.assertIn("FEMALE_PERSONA_AND_TRAINING_PLAN.md",text)
        self.assertIn("ULTRA-FEM-01",(ROOT/"persona/ultra/FEMALE_PERSONA_AND_TRAINING_PLAN.md").read_text())
    def test_style_plan_clear_training_gap(self):
        plan=(ROOT/"persona/ultra/FEMALE_PERSONA_AND_TRAINING_PLAN.md").read_text()
        self.assertIn("1,000-DIALOGUE SFT AND HUMAN-GOLD REVIEW STILL PENDING",plan)
        self.assertIn("held-out",plan)
        self.assertIn("minors",plan)
        self.assertIn("September 2002",plan)

class RawDownloadManifestTests(unittest.TestCase):
    def record(self):
        return {"publication":"nintendo_power","issue_id":"issue_001",
                "cover_date":"1988-07","source_url":"https://archive.org/download/test/a.pdf",
                "filename":"a.pdf","expected_bytes":123456,"training_rights":"not_cleared"}
    def test_example_admitted_for_private_research(self):
        self.assertEqual(raw.check(self.record())["training_rights"],"not_cleared")
    def test_future_publication_date_blocked(self):
        r=self.record();r["cover_date"]="2004-01"
        with self.assertRaisesRegex(ValueError,"out of era"):
            raw.check(r)
    def test_unsafe_path_blocked(self):
        r=self.record();r["filename"]="../escape.pdf"
        with self.assertRaisesRegex(ValueError,"unsafe"):
            raw.check(r)
    def test_unapproved_host_blocked(self):
        r=self.record();r["source_url"]="https://example.com/random.pdf"
        with self.assertRaisesRegex(ValueError,"allowlisted"):
            raw.check(r)
    def test_unauthorized_training_flag_blocked(self):
        r=self.record();r["training_rights"]="approved"
        with self.assertRaisesRegex(ValueError,"must not assert"):
            raw.check(r)
    def test_large_file_guard(self):
        r=self.record();r["expected_bytes"]=501*1024*1024
        with self.assertRaisesRegex(ValueError,"out-of-bounds"):
            raw.check(r)
    def test_no_network_on_manifest_validation(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/"manifest.jsonl"
            p.write_text(json.dumps(self.record())+"\n")
            entries=raw.manifest_rows(p)
            self.assertEqual(len(entries),1)

if __name__=="__main__":
    unittest.main()
