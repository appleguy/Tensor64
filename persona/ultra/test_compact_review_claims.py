"""Regression guards for read-only Ultra semantic review and claim evidence ledgers."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib,json,unittest
from urllib.parse import urlparse
import compare_microanswers as cmp

ROOT=Path(__file__).resolve().parents[2]
PILOT=ROOT/"persona/ultra/staging/ultra_female_sft_shard_00.jsonl"
REV=ROOT/"docs/research_notes/2026-10-11_ultra_microanswer20_semantic_desk_review.json"
CLAIMS=ROOT/"docs/research_notes/2026-10-11_ultra_technical_claim_ledger_64.json"
V2=ROOT/"persona/ultra/staging/ultra_microanswer_proposals_20_v2.json"
V4=ROOT/"persona/ultra/staging/ultra_microanswer_proposals_20_v4.json"
TOKENIZER=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json")

class ReviewInvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review=json.loads(REV.read_text())
        cls.claims=json.loads(CLAIMS.read_text())
        cls.pilot=[json.loads(line) for line in PILOT.read_text().splitlines() if line.strip()]
        cls.v2=json.loads(V2.read_text())
        cls.v4=json.loads(V4.read_text())
    def test_review_immutable_source_and_distinct_ids(self):
        r=self.review
        self.assertEqual(hashlib.sha256(PILOT.read_bytes()).hexdigest(),r["source_pilot_sha256"])
        self.assertEqual(hashlib.sha256(V2.read_bytes()).hexdigest(),r["source_proposal_sha256"])
        ids=[x["id"] for x in r["decisions"]]
        self.assertEqual(len(ids),20)
        self.assertEqual(len(set(ids)),20)
        self.assertEqual(set(ids),{x["id"] for x in self.v2["proposals"]})
        self.assertEqual(r["human_gold_approved"],0)
        self.assertFalse(r["training_admission"])
    def test_review_honestly_flags_3_revisions(self):
        r=self.review
        self.assertEqual({x["id"] for x in r["decisions"] if x["requires_revision"]},
                         {"UF-SS-00-059","UF-SS-00-075","UF-SS-00-086"})
        self.assertEqual(r["counts"]["requires_revision"],3)
        self.assertEqual(r["counts"]["semantic"]["PASS"],17)
        self.assertEqual(r["counts"]["semantic"]["REVISE"],3)
    def test_v4_only_changes_3_reviewed_revisions_from_v2(self):
        v2={x["id"]:x for x in self.v2["proposals"]}
        v4={x["id"]:x for x in self.v4["proposals"]}
        self.assertEqual(set(v2),set(v4))
        changed={rid for rid in v2 if v2[rid]["proposed_short_answer"]!=v4[rid]["proposed_short_answer"]}
        self.assertEqual(changed,{"UF-SS-00-059","UF-SS-00-075","UF-SS-00-086"})
        self.assertFalse(self.v4["training_admission"])
    def test_claim_ledger_covers_each_technical_record(self):
        eligible={r["id"] for r in self.pilot if r["style_lane"]=="technical_general_help"}
        self.assertEqual(len(eligible),52)
        self.assertEqual(len(self.claims["claims"]),64)
        self.assertEqual({x["id"] for x in self.claims["claims"]},eligible)
        self.assertEqual(self.claims["technical_records_covered"],52)
        self.assertEqual(self.claims["atomic_claims"],64)
    def test_claims_use_https_and_never_imply_human_gold(self):
        for x in self.claims["claims"]:
            p=urlparse(x["source_url"])
            self.assertEqual(p.scheme,"https")
            self.assertTrue(p.netloc)
            self.assertTrue(x["claim"])
            self.assertTrue(x["uncertainty_or_followup"])
            self.assertFalse(x["human_approved"])
            self.assertFalse(x["training_admission"])
        self.assertEqual(self.claims["human_approved"],0)
        self.assertFalse(self.claims["admitted_to_training"])
        self.assertEqual(sum(self.claims["status_counts"].values()),64)
    @unittest.skipUnless(TOKENIZER.is_file(),"Real tokenizer asset not available")
    def test_real_tokenizer_20_microanswers_within_20_tokens(self):
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(TOKENIZER))
        v=cmp.run(PILOT,V4,TOKENIZER,tok)
        self.assertEqual(v["count"],20)
        self.assertTrue(v["all_proposals_shorten"])
        self.assertEqual(v["proposals_over_20_tokens"],0)
        self.assertFalse(v["training_admission"])

if __name__=="__main__":unittest.main()
