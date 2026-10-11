"""Offline regression tests for raw scan SHA-256 ledger auditor."""
from __future__ import annotations
import hashlib,json,tempfile
from pathlib import Path
import unittest
import audit_raw_magazines as au
class AuditTests(unittest.TestCase):
    def create(self,td):
        root=Path(td)/"raw"
        scan=root/"nintendo_power"/"issue_007.pdf"
        scan.parent.mkdir(parents=True)
        blob=b"%PDF-1.4\n"+b"fake test fixture "*1000
        scan.write_bytes(blob)
        manifest=Path(td)/"manifest.jsonl"
        manifest.write_text(json.dumps({"publication":"nintendo_power","issue_id":"issue_007",
            "filename":"issue_007.pdf","expected_bytes":len(blob),
            "training_rights":"not_cleared"})+"\n")
        ledger=Path(td)/"ledger.jsonl"
        ledger.write_text(json.dumps({"publication":"nintendo_power","issue_id":"issue_007",
            "status":"downloaded_verified","actual_bytes":len(blob),
            "training_rights":"not_cleared","sha256":hashlib.sha256(blob).hexdigest()})+"\n")
        return root,scan,manifest,ledger
    def test_verified_file(self):
        with tempfile.TemporaryDirectory() as td:
            root,scan,m,l=self.create(td)
            report=au.audit(m,l,root)
            self.assertEqual(report["verified_files"],1)
            self.assertEqual(report["verified_bytes"],scan.stat().st_size)
            self.assertEqual(report["nintendo_power_issues_complete"],1)
            self.assertEqual(report["nintendo_power_target_issues"],160)
    def test_digest_tampering_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root,scan,m,l=self.create(td)
            scan.write_bytes(scan.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError,"size mismatch"):
                au.audit(m,l,root)
    def test_partial_cannot_count(self):
        with tempfile.TemporaryDirectory() as td:
            root,scan,m,l=self.create(td)
            scan.rename(scan.with_suffix(".pdf.part"))
            with self.assertRaisesRegex(ValueError,"missing scan"):
                au.audit(m,l,root)
    def test_lack_training_rights_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root,scan,m,l=self.create(td)
            raw=json.loads(m.read_text())
            raw["training_rights"]="approved"
            m.write_text(json.dumps(raw)+"\n")
            with self.assertRaisesRegex(ValueError,"training rights"):
                au.audit(m,l,root)
if __name__=="__main__":unittest.main()
