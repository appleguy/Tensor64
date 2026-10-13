"""Pure CPU tests of doc-level exclusion view and SHA-pinned audit admission."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import (
    FIXTURE_SHA, TOKENIZER_SHA, exclusion_ranges, filter_live_sampler,
    pinned_exclusion_groups, sha,
)


class FakeSampler:
    names = ["general"]
    def __init__(self):
        self.docs = {"general": [(0,5),(5,10)]}
        self.total_starts = {"general": 8}
        self.cumulative_starts = {"general": None}


class LockedExclusionTests(unittest.TestCase):
    def test_valid_banned_doc_removed_from_samplable_windows(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            a,b="a"*64, "b"*64
            idx=d/"train_general.doc_spans.jsonl"
            idx.write_text(
                json.dumps({"start":0,"end":5,"sha256":a})+"\n"+
                json.dumps({"start":5,"end":10,"sha256":b})+"\n")
            sampler=FakeSampler()
            report=filter_live_sampler(sampler,d,"train",{"general":{a}})
            self.assertEqual(sampler.docs["general"],[(5,10)])
            self.assertEqual(sampler.total_starts["general"],4)
            self.assertEqual(report["general"]["eligible_start_positions_removed"],4)
            self.assertEqual(report["general"]["documents_excluded"],1)

    def test_missing_excluded_sha_must_fail(self):
        with tempfile.TemporaryDirectory() as td:
            idx=Path(td)/"train_general.doc_spans.jsonl"
            idx.write_text(json.dumps({"start":0,"end":5,"sha256":"b"*64})+"\n")
            with self.assertRaises(RuntimeError):
                exclusion_ranges(idx,{"a"*64})

    def test_complete_48_prompt_audit_requires_both_splits_and_families(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"audit.json"
            audit = {
                "schema":"t64-compiled-english-facts-eval-exact-subsequence-audit-v1",
                "corpus_manifest_sha256":"c"*64,
                "tokenizer_sha256":TOKENIZER_SHA,
                "eval_fixture_sha256":FIXTURE_SHA,
                "prompt_count":48,
                "unique_encoded_variants":288,
                "full_semantic_or_paraphrase_disjointness_proven":False,
                "scan_targets":[
                    {"split":s,"family":f,"patterns_checked":288,
                     "exact_hit_count":(1 if (s,f)==("train","general") else 0)}
                    for s in ("train","val") for f in ("general","reasoning")
                ],
                "total_exact_hits":1,
                "exact_hits":[{"split":"train","family":"general",
                               "eval_id":"EF128-003","doc_sha256":"a"*64}],
            }
            p.write_text(json.dumps(audit))
            group=pinned_exclusion_groups(p,sha(p),"c"*64)
            self.assertEqual(group["train"]["general"],{"a"*64})
            self.assertFalse(group["val"]["reasoning"])
            audit["scan_targets"].pop()
            p.write_text(json.dumps(audit))
            with self.assertRaises(RuntimeError):
                pinned_exclusion_groups(p,sha(p),"c"*64)

if __name__=="__main__":
    unittest.main()
