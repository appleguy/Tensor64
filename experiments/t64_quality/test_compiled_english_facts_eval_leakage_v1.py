"""CPU-only synthetic tests of compiled uint16 search and document boundaries."""
from __future__ import annotations

from array import array
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.audit_compiled_english_facts_eval_leakage_v1 import (
    find_patterns, load_spans, patterns_for_prompts,
)


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return FakeEncoding([ord(x) % 8190 + 2 for x in text])


class CompiledEvalLeakTest(unittest.TestCase):
    def test_boundary_crossing_is_not_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            words = [10,20,30,40,50,60,70,80]
            (path/"docs.bin").write_bytes(array("H", words).tobytes())
            h = "a" * 64
            (path/"index.jsonl").write_text(
                json.dumps({"start":0,"end":4,"sha256":h})+"\n"+
                json.dumps({"start":4,"end":8,"sha256":"b"*64})+"\n"
            )
            starts, ends, hashes = load_spans(path/"index.jsonl", 8)
            crossing = array("H", [30,40,50]).tobytes()
            valid = array("H", [50,60,70]).tobytes()
            variants = {
                crossing:[{"eval_id":"E1","variant":"bare","pattern_tokens":3}],
                valid:[{"eval_id":"E2","variant":"user","pattern_tokens":3}],
            }
            hits,counts,n = find_patterns(path/"docs.bin",starts,ends,hashes,variants)
            self.assertEqual(n,2)
            self.assertEqual(counts["cross_document"],1)
            self.assertEqual(len(hits),1)
            self.assertEqual(hits[0]["doc_sha256"],"b"*64)
            self.assertEqual(hits[0]["doc_offset_tokens"],0)

    def test_compiled_spans_require_contiguity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.jsonl"
            p.write_text(json.dumps({"start":1,"end":5,"sha256":"c"*64})+"\n")
            with self.assertRaises(ValueError):
                load_spans(p,5)

    def test_all_six_framings_and_no_extra_special_tokens(self):
        prompts=[{"id":"E1","prompt":"What is weather?"}]
        patterns=patterns_for_prompts(prompts,FakeTokenizer())
        self.assertEqual(sum(len(v) for v in patterns.values()),6)
        variants={identity["variant"] for row in patterns.values() for identity in row}
        self.assertEqual(variants,{"bare_question","space_question","user_turn",
                                   "newline_user_turn","user_prefix","newline_user_prefix"})


if __name__ == "__main__":
    unittest.main()
