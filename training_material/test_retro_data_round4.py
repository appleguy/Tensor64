#!/usr/bin/env python3
"""Round-4 data trust/provenance regression tests, CPU-only and offline."""
from __future__ import annotations
import hashlib,json,pathlib,tempfile,unittest

import build_retro_eval_v3 as v3
import contamination_screen as cs
import clean_pd_books as pb
import extract_pandocs_provenance as pd
import tokenizer_fertility_diagnostic as tf

HERE=pathlib.Path(__file__).resolve().parent


class EvalTests(unittest.TestCase):
    def test_300_case_frozen_fixture(self):
        data=(HERE/"retro_eval_300_v3.jsonl").read_bytes()
        lock=json.loads((HERE/"retro_eval_300_v3.lock.json").read_text())
        self.assertEqual(hashlib.sha256(data).hexdigest(),lock["sha256"])
        rows=[json.loads(s) for s in data.decode().splitlines()]
        self.assertEqual(len(rows),300)
        self.assertEqual(len({r["id"] for r in rows}),300)
        self.assertEqual(sum(r["kind"]=="factual_anchor" for r in rows),150)
        self.assertEqual(len({r["independent_fact_id"] for r in rows if r["kind"]=="factual_anchor"}),150)
        self.assertEqual(sum(r["kind"]=="factual_paraphrase" for r in rows),90)
        self.assertFalse(lock["human_gold_certified"])

    def test_rfc_evidence_hashed_and_line_located(self):
        rows=[json.loads(s) for s in (HERE/"retro_eval_300_v3.jsonl").read_text().splitlines()]
        rfc=[r for r in rows if r["id"].startswith("t64_v3_fact_")]
        self.assertEqual(len(rfc),90)
        pinned=json.loads((HERE/"source_manifests/rfc_eval_snapshot_hashes.json").read_text())
        self.assertTrue(all(r["source_sha256"]==pinned[r["source_url"].split("rfc")[-1].split(".")[0]] for r in rfc))
        self.assertTrue(all("original plain-text line" in r["evidence_locator"] for r in rfc))

    def test_corrected_seed_stays_blocked(self):
        corrected=[json.loads(s) for s in (HERE/"corrected_retro_seeds_v1.jsonl").read_text().splitlines()]
        evidence=json.loads((HERE/"seed_claim_evidence_v1.json").read_text())["records"]
        self.assertEqual(len(corrected),len(evidence))
        self.assertEqual({r["seed_id"] for r in evidence},{r["seed_id"] for r in corrected})
        self.assertTrue(all(not r["eligible_for_training"] for r in corrected))
        self.assertTrue(all(not r["approved_for_training"] for r in evidence))


class ContaminationTests(unittest.TestCase):
    def test_exact_and_paraphrase_shingles(self):
        self.assertEqual(cs.score("Game Boy has a ROM bank","Game Boy has a ROM bank")["level"],"exact")
        s=cs.score("How does the Game Boy OAM memory work?",
                   "The Game Boy OAM memory works by using OAM memory registers in the Game Boy.")
        self.assertIsNotNone(s["level"])

    def test_unknown_topic_does_not_match(self):
        self.assertIsNone(cs.score("How does DNS MX work?","The dolphin swims under the reef.")["level"])

    def test_explicit_topic_holdout_blocks_even_low_similarity(self):
        tr={"unrelated.txt":"The rarest violet wildflower grows on the hill."}
        ev=[{"id":"eval1","question":"How large is Game Boy RAM?","gold_answer":"8 KiB",
             "domain":"game_boy_hardware","source_family":"pandocs_memory_map"}]
        out=cs.scan(tr,ev,block_domains=("game_boy_hardware",))
        self.assertEqual(out["hard_topic_holdout_count"],1)
        self.assertIn("eval1",out["hard_topic_holdout_ids"])

    def test_no_source_data_in_report_candidate(self):
        report=cs.scan({"one.md":"A Game Boy OAM register appears in a document."},
                       [{"id":"q1","question":"What is a Game Boy OAM register?",
                         "gold_answer":"A register.","domain":"game_boy_hardware"}])
        self.assertTrue(all("text" not in x for x in report["candidates"]))


class CleaningTests(unittest.TestCase):
    def test_gutenberg_extracts_only_book_content(self):
        book=("Header\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
              +("A paragraph in the old book.\n\n"*60)
              +"*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nFooter\n")
        out=pb.clean(book)
        self.assertNotIn("START OF",out)
        self.assertNotIn("Footer",out)
        self.assertIn("A paragraph",out)

    def test_gutenberg_rejects_missing_markers(self):
        with self.assertRaises(ValueError):
            pb.clean("I made up a book. "*100)

    def test_markdown_line_provenance(self):
        text="# Heading\n\nThis is paragraph one and it is long enough to be retained.\n\n"
        txt,paras=pd.extract(text)
        self.assertIn("paragraph one",txt)
        self.assertEqual(paras[0]["line_start"],3)
        self.assertEqual(paras[0]["line_end"],3)

    def test_tokenizer_cannot_train_on_v3_eval(self):
        with self.assertRaisesRegex(ValueError,"evaluation fixture"):
            tf.collect([HERE/"retro_eval_300_v3.jsonl"])


if __name__=="__main__":
    unittest.main()
