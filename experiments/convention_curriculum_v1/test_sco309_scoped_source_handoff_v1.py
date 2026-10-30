#!/usr/bin/env python3
"""SCO-309 scoped curriculum audit tests; no GPU, no locked eval content."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import build_source_reviewed_panel_v1 as build
import compile_source_scoped_handoff_v1 as handoff


ROOT=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030")
PANEL=ROOT/"ASSISTANT_REVIEWED_PANEL_v1"
NATIVE=ROOT/"SCOPED_NATIVE_HANDOFF_v1"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class ScopedReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PANEL.is_dir() or not NATIVE.is_dir():
            raise unittest.SkipTest("private scoped source fixtures unavailable")
        cls.review=json.loads((PANEL/"REVIEWED_SOURCE_PANEL.json").read_text())
        cls.receipt=json.loads((NATIVE/"NATIVE_HANDOFF.json").read_text())
        cls.train=handoff.rows(PANEL/"train.jsonl")
        cls.dev=handoff.rows(PANEL/"inner_dev.jsonl")

    def test_frozen_source_anchor_receipts(self):
        self.assertEqual(self.review["source_count"],7)
        self.assertEqual(self.review["primary_source_anchor_checks"],21)
        for src in handoff.rows(PANEL/"sources.jsonl"):
            p=Path(src["original_source_file"])
            self.assertEqual(sha(p),src["source_snapshot_sha256"])
            text=build.extract_source_text(p)
            for anchor in src["factual_anchors"]:
                self.assertIn(build.normalize(anchor),text)

    def test_entire_panel_train_inner_dev_counts(self):
        self.assertEqual(len(self.train),30)
        self.assertEqual(len(self.dev),40)
        self.assertEqual(set(r["role"] for r in self.train),{"train"})
        self.assertEqual(set(r["role"] for r in self.dev),{"inner_dev"})
        self.assertFalse(self.review["production_training_approved"])

    def test_distinct_macro_families_across_split(self):
        self.assertTrue(set(r["macro_family"] for r in self.train)
                          .isdisjoint(r["macro_family"] for r in self.dev))
        self.assertTrue(set(r["source_group"] for r in self.train)
                          .isdisjoint(r["source_group"] for r in self.dev))

    def test_legacy_astro_overlap_not_silenced(self):
        audit=self.receipt["source_family_scope_audit"]
        self.assertTrue(audit["within_panel_source_and_macro_disjoint"])
        self.assertEqual(audit["within_panel_cross_split_6gram_hits"],0)
        self.assertIn("space_astronomy",audit["prior_starter_macro_overlap"])
        self.assertFalse(self.receipt["global_disjointness_proven"])

    def test_duplicate_source_family_fails_closed(self):
        train=[dict(self.train[0])]
        dev=[dict(self.dev[0],macro_family=train[0]["macro_family"])]
        with self.assertRaisesRegex(ValueError,"macro family"):
            handoff.audit_pairwise(train,dev,[])

    def test_sixgram_cross_split_fails(self):
        train=[dict(self.train[0])]
        dev=[dict(self.dev[0],macro_family="outside")]
        train[0]["messages"]=[{"role":"user","content":"A question about falling rain moves water"},{"role":"assistant","content":"Yes."}]
        dev[0]["messages"]=[{"role":"user","content":"A question about falling rain moves water"},{"role":"assistant","content":"Correct."}]
        with self.assertRaisesRegex(ValueError,"lexical overlap"):
            handoff.audit_pairwise(train,dev,[])

    def test_native_handoff_source_files_exact_hash(self):
        for name,meta in self.receipt["files"].items():
            p=NATIVE/name
            self.assertEqual(sha(p),meta["sha256"])
            self.assertEqual(p.stat().st_size,meta["bytes"])
        self.assertEqual(self.receipt["tokenizer_sha256"],build.TOKENIZER_SHA)

    def test_native_train_dev_masks_eos_and_documents(self):
        for role,stem in handoff.SPLIT_FILES.items():
            data=(NATIVE/(stem+".bin")).read_bytes()
            mask=(NATIVE/(stem+".assistant_mask.bin")).read_bytes()
            spans=handoff.rows(NATIVE/(stem+".doc_spans.jsonl"))
            ids=struct.unpack("<"+"H"*(len(data)//2),data)
            self.assertEqual(len(ids),len(mask))
            self.assertEqual(self.receipt["per_role"][role]["records"],len(spans))
            self.assertEqual(self.receipt["per_role"][role]["assistant_target_tokens"],sum(mask))
            cursor=0
            for row in spans:
                self.assertEqual(row["start"],cursor)
                self.assertEqual(ids[row["end"]-1],0)
                self.assertEqual(mask[row["end"]-1],1)
                self.assertEqual(row["assistant_target_tokens"],sum(mask[cursor:row["end"]]))
                self.assertLess(row["end"]-cursor,256)
                self.assertEqual(row["role"],role)
                self.assertEqual(len(row["inference_prefix_ids_sha256"]),64)
                cursor=row["end"]
            self.assertEqual(cursor,len(ids))

    def test_source_approval_never_production(self):
        for row in self.train+self.dev:
            self.assertTrue(row["approved_for_pilot_only"])
            self.assertFalse(row["approved_for_production"])
            self.assertFalse(row["global_source_disjointness_proven"])
        self.assertFalse(self.receipt["production_training_ready"])
        self.assertFalse(self.receipt["trainer_consumer_live_tested"])

    def test_qwen_history_review_counts(self):
        path=ROOT/"QWEN_16_ASSISTANT_PRIMARY_REVIEW_v1.json"
        if not path.exists():self.skipTest("Qwen review not present")
        j=json.loads(path.read_text())
        self.assertEqual(j["count_by_status"]["assistant_primary_source_factual_supported"],10)
        self.assertEqual(j["count_by_status"]["HOLD_SEPARATE_NONFACT_LANE"],6)
        self.assertFalse(j["production_training_approved"])

    def test_staged_usgs_holds_not_promoted(self):
        j=json.loads((ROOT/"USGS_8_ASSISTANT_SOURCE_DISPOSITIONS_v1.json").read_text())
        self.assertEqual(len(j["rows"]),8)
        self.assertTrue(all(not row["role_mutated"] and not row["production_approved"]
                            for row in j["rows"]))

    def test_handoff_same_reviewed_source_registry(self):
        self.assertEqual(self.receipt["source_registry_sha256"],sha(PANEL/"sources.jsonl"))
        self.assertEqual(self.receipt["source_review_sha256"],sha(PANEL/"REVIEWED_SOURCE_PANEL.json"))


if __name__=="__main__":
    unittest.main()
