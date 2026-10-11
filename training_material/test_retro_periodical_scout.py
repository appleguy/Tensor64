#!/usr/bin/env python3
"""Offline tests for periodical source catalog, private queue and rights tags."""
from __future__ import annotations
import pathlib,sys,json,tempfile,unittest,io
from unittest.mock import patch
import retro_publication_scout as scout
import retro_archive_candidates as ia

class ScoutTests(unittest.TestCase):
    def make_selection(self):
        data={"selected":{},"gaps":list(range(2,161)),"weak_text":[1]}
        data["selected"]["1"]={"issue":1,"cover_date":"1988-07",
            "identifier":"archive-test","djvu":{"name":"file_djvu.txt","size":120}}
        return data
    def test_date_and_range(self):
        data=self.make_selection()
        data["selected"]["1"]["cover_date"]="2003-01"
        with self.assertRaisesRegex(ValueError,"post-era"):
            scout.catalog(data)
    def test_selected_counts_not_download_counts(self):
        stats,rows=scout.catalog(self.make_selection())
        self.assertEqual(stats["selected_issue_records"],1)
        self.assertEqual(stats["total_listed_ocr_bytes"],120)
        self.assertEqual(stats["missing_issue_numbers"],list(range(2,161)))
        self.assertEqual(rows[0]["source_status"],"catalog_listed_not_download_verified")
        self.assertEqual(rows[0]["training_rights"],"not_cleared")
        self.assertFalse(rows[0]["download_attempted_by_this_script"])
    def test_missing_ocr_fails(self):
        data=self.make_selection()
        data["selected"]["1"]["djvu"]=None
        with self.assertRaisesRegex(ValueError,"missing OCR"):
            scout.catalog(data)
    def test_gap_report_must_agree(self):
        data=self.make_selection();data["gaps"]=[]
        with self.assertRaisesRegex(ValueError,"differ"):
            scout.catalog(data)
    def test_public_catalog_rights_not_approved(self):
        reg,queue=scout.make_report(self.make_selection())
        self.assertEqual(len(reg["public_source_registry"]),13)
        self.assertEqual(len(queue),1)
        self.assertFalse(any(s.get("rights")=="approved" for s in reg["public_source_registry"]))
    def test_ia_sources_are_metadata_not_issues(self):
        payload={"response":{"numFound":23,"docs":[{"identifier":"a"},{"identifier":"b"}]}}
        response=io.BytesIO(json.dumps(payload).encode())
        with patch("retro_archive_candidates.urllib.request.urlopen", return_value=response) as mocked:
            result=ia.lookup("Computer Gaming World",rows=2)
        self.assertEqual(result["numFound"],23)
        self.assertEqual(result["sampled_identifier_count"],2)
        self.assertEqual(result["sampled_identifiers"],["a","b"])
        url=mocked.call_args.args[0].full_url
        self.assertIn("advancedsearch.php",url)
        self.assertNotIn("/download/",url)
    def test_ia_metadata_report_contract(self):
        self.assertTrue(all(isinstance(a,str) and isinstance(b,str) for a,b in ia.TITLES))

if __name__=="__main__":unittest.main()
