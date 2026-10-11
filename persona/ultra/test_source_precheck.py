"""Fail-closed invariants for independent, non-human SFT source precheck."""
from __future__ import annotations
import hashlib, json, unittest
from pathlib import Path
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[2]
class IndependentReviewTests(unittest.TestCase):
    def setUp(self):
        self.pilot=ROOT/"persona/ultra/staging/ultra_female_sft_shard_00.jsonl"
        self.queue=ROOT/"persona/ultra/staging/ultra_female_sft_shard_00_human_review_queue.json"
        self.review=ROOT/"docs/research_notes/2026-10-11_ultra_sft100_source_precheck_18.json"
        self.packet=json.loads(self.review.read_text())
    def test_hash_and_exact_queue_membership(self):
        self.assertEqual(hashlib.sha256(self.pilot.read_bytes()).hexdigest(),
                         self.packet["source_pilot_sha256"])
        q=json.loads(self.queue.read_text())
        ids=[x["id"] for x in q["review_jobs"]]
        self.assertEqual(len(ids),18)
        self.assertEqual(set(ids),set(self.packet["reviewed_ids"]))
        self.assertEqual(set(ids),{x["id"] for x in self.packet["cases"]})
    def test_no_implied_human_gold_or_training_rights(self):
        self.assertEqual(self.packet["human_approved"],0)
        self.assertFalse(self.packet["training_admission"])
        self.assertEqual(self.packet["review_status"],"DESK_RESEARCH_PRECHECK_NOT_HUMAN_GOLD")
        for x in self.packet["cases"]:
            self.assertEqual(x["human_review_status"],"PENDING_HUMAN")
            self.assertTrue(x["remaining_review"])
    def test_source_links_ground_specific_scopes(self):
        self.assertIn("source_supported",{x["precheck_status"] for x in self.packet["cases"]})
        for x in self.packet["cases"]:
            for url in x["reference_urls"]:
                p=urlparse(url)
                self.assertEqual(p.scheme,"https")
                self.assertTrue(p.netloc)
        for chosen in ("UF-SS-00-086","UF-SS-00-092","UF-SS-00-095","UF-SS-00-100"):
            r=next(x for x in self.packet["cases"] if x["id"]==chosen)
            self.assertTrue(r["reference_urls"])
    def test_boundary_uncertainty_is_preserved(self):
        r=next(x for x in self.packet["cases"] if x["id"]=="UF-SS-00-090")
        self.assertEqual(r["precheck_status"],"needs_human_boundary_judgment")
        self.assertFalse(self.packet["training_admission"])
if __name__=="__main__":unittest.main()
