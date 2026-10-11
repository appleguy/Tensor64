"""Independent QA for manually linked claim-level primary evidence.

Only checks metadata and immutable source attribution. It explicitly does not
claim that the cited sources or SFT output have received human gold approval.
"""
from __future__ import annotations
import hashlib,json,unittest
from pathlib import Path
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[2]
LEDGER=ROOT/"docs/research_notes/2026-10-11_ultra_owner_primary_evidence_supplement_14.json"
SFT=ROOT/"persona/ultra/staging/ultra_female_sft_shard_00.jsonl"

class EvidenceSupplementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit=json.loads(LEDGER.read_text())
        cls.rows=[json.loads(x) for x in SFT.read_text().splitlines() if x.strip()]
    def test_source_snapshot_exact(self):
        self.assertEqual(hashlib.sha256(SFT.read_bytes()).hexdigest(),self.audit["original_sft_sha256"])
        self.assertEqual(len(self.rows),100)
        self.assertEqual(len(self.audit["claims"]),14)
        self.assertEqual(self.audit["claim_count"],14)
    def test_each_atomic_claim_attaches_to_real_technical_dialogue(self):
        original={r["id"]:r for r in self.rows}
        keys=set()
        for claim in self.audit["claims"]:
            rid=claim["record_id"]
            self.assertIn(rid,original)
            self.assertEqual(original[rid]["style_lane"],"technical_general_help")
            self.assertNotIn((rid,claim["claim_key"]),keys)
            keys.add((rid,claim["claim_key"]))
            self.assertTrue(claim["claim"].strip())
            self.assertTrue(claim["caveat"].strip())
    def test_links_valid_and_period_distinctions_preserved(self):
        allowed={"PERIOD_PRIMARY","PERIOD_PRIMARY_PARTIAL","PERIOD_STANDARD",
                 "MANUFACTURER_RETROSPECTIVE","NASA_CURRENT_SAFETY","NASA_RETROSPECTIVE_SCIENCE"}
        categories=set()
        for c in self.audit["claims"]:
            categories.add(c["evidence_class"])
            self.assertIn(c["evidence_class"],allowed)
            url=urlparse(c["source_url"])
            self.assertEqual(url.scheme,"https")
            self.assertTrue(url.hostname)
            self.assertTrue(c["reference_location"])
        self.assertIn("PERIOD_PRIMARY",categories)
        self.assertIn("MANUFACTURER_RETROSPECTIVE",categories)
        self.assertIn("PERIOD_PRIMARY_PARTIAL",categories)
    def test_no_human_gold_or_copyright_claim(self):
        self.assertEqual(self.audit["human_approved"],0)
        self.assertFalse(self.audit["training_admission"])
        self.assertEqual(self.audit["source_check_scope"],"specific atomic claim only; no certification of full conversation")
        for claim in self.audit["claims"]:
            self.assertEqual(claim["human_review"],"PENDING")
            self.assertFalse(claim["training_admission"])
    def test_known_unverified_detail_not_represented_as_primary(self):
        c=next(x for x in self.audit["claims"] if x["record_id"]=="UF-SS-00-095")
        self.assertEqual(c["evidence_class"],"PERIOD_PRIMARY_PARTIAL")
        self.assertIn("location still needs",c["caveat"])
if __name__=="__main__":unittest.main()
