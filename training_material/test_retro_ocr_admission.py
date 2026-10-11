"""Synthetic fail-closed tests for temporal page admission."""
import json
from pathlib import Path
import tempfile
import unittest
from retro_ocr_admission import build


def store(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))


class TemporalAdmissionTests(unittest.TestCase):
    def run_fixture(self, mismatch=False):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            src=root/"derived_ocr/runs/audit/pages.jsonl"
            row={"page_id":"pub:issue@aaaaaaaaaaaaaaaa:p0002",
                 "source_id":"pub:issue","sha256":"a"*64,
                 "ordinal_1based":2}
            store(src,[row])
            exclusion=root/"derived_ocr/runs/filter/probable_nonperiod_archive_pages.jsonl"
            store(exclusion,[{"page_id":row["page_id"],
                "source_sha256":("b"*64 if mismatch else "a"*64),
                "reference_family":"retromags_black","human_verified":False}])
            if mismatch:
                with self.assertRaises(ValueError):
                    build(root,["audit"],"filter","output")
            else:
                build(root,["audit"],"filter","output")
                summary=json.loads((root/"derived_ocr/runs/output/page_level_temporal_summary.json").read_text())
                self.assertEqual(summary["known_later_archive_credit_candidates"],1)
                manifest=(root/"derived_ocr/runs/output/page_level_temporal_admission.jsonl").read_text()
                self.assertFalse(json.loads(manifest)["may_enter_training"])

    def test_exact_source_binding(self):
        self.run_fixture(False)

    def test_wrong_sha_refused(self):
        self.run_fixture(True)


if __name__=="__main__":
    unittest.main()
