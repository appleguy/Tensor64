#!/usr/bin/env python3
"""Regression tests for Tensor64 corrected-data and dry-run controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import corpus_manifest as cm
import ingest_verified_text as iv
import build_retro_eval_v2 as ev
import mixture_dry_run as mix
import tokenizer_fertility_diagnostic as tok

HERE = Path(__file__).resolve().parent


def make_source(sid: str, family: str, text: str) -> dict:
    return {
        "schema_version": cm.SCHEMA_VERSION, "source_id": sid, "source_family": family,
        "source_url": "https://example.org/research/" + sid, "revision": "2026-10-11",
        "artifact_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "captured_at": "2026-10-11", "publication_date": "1998-06-01",
        "license_expression": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "rights_status": "approved", "permitted_uses": ["pretrain"],
        "pii_status": "none", "temporal_class": "era_original",
        "known_by_date": "1998-06-01", "visibility": "private_text", "takedown": False
    }


def fixtures(base: Path, *, bad_sha: bool = False, rights: str = "approved"):
    root = base / "inputs"
    root.mkdir()
    p = root / "tiny.txt"
    p.write_text("The Game Boy has four buttons.\n")
    row = make_source("synthetic_01", "private_synthetic", p.read_text())
    if bad_sha:
        row["artifact_sha256"] = "0"*64
    if rights != "approved":
        row["rights_status"] = rights
        row["permitted_uses"] = []
    manifest = base / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    lock = base / "manifest.lock.json"
    lock.write_text(json.dumps(cm.make_lock(cm.load_manifest(manifest))))
    mapping = base / "map.json"
    mapping.write_text(json.dumps({"synthetic_01": {"path": "tiny.txt", "format": "text"}}))
    return manifest, lock, root, mapping


class CorrectedSeedTests(unittest.TestCase):
    def test_all_nineteen_corrected_and_quarantined(self):
        draft = [json.loads(line) for line in (HERE / "corrected_retro_seeds_v1.jsonl").read_text().splitlines()]
        triage = json.loads((HERE / "seed_factual_review_2026-10-11.json").read_text())["entries"]
        self.assertEqual(len(draft), 19)
        self.assertEqual({row["seed_id"] for row in draft}, {row["seed_id"] for row in triage})
        self.assertTrue(all(row["eligible_for_training"] is False for row in draft))
        self.assertTrue(all(row["evidence_urls"] for row in draft))
        by_key = {row["question_key"]: row for row in draft}
        self.assertIn("IDSPISPOPD", by_key["doom_cheats"]["output"])
        self.assertIn("cannot assign Iron Boots to a C-button", by_key["oot_iron_boots"]["output"])
        self.assertIn("bits/s", by_key["v90_handshake"]["output"])


class IngestionTests(unittest.TestCase):
    def test_admitted_source_counts_real_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            m, l, root, mapping = fixtures(Path(td))
            r = iv.ingest(m, l, root, mapping)
            self.assertEqual(r["unique_text_examples"], 1)
            self.assertEqual(r["input_sources"], 1)
            self.assertIsNone(r["token_count"])

    def test_file_sha_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as td:
            m, l, root, mapping = fixtures(Path(td), bad_sha=True)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                iv.ingest(m, l, root, mapping)

    def test_rights_review_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            m, l, root, mapping = fixtures(Path(td), rights="review_required")
            with self.assertRaisesRegex(ValueError, "not eligible"):
                iv.ingest(m, l, root, mapping)

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            m, l, root, mapping = fixtures(Path(td))
            (root / "link.txt").symlink_to(root / "tiny.txt")
            mapping.write_text(json.dumps({"synthetic_01": {"path": "link.txt", "format": "text"}}))
            with self.assertRaisesRegex(ValueError, "symlinks forbidden"):
                iv.ingest(m, l, root, mapping)

    def test_lock_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            m, l, root, mapping = fixtures(Path(td))
            lock = json.loads(l.read_text())
            lock["manifest_sha256"] = "0" * 64
            l.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, "lock mismatch"):
                iv.ingest(m, l, root, mapping)

    def test_parent_path_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            m, l, root, mapping = fixtures(Path(td))
            mapping.write_text(json.dumps({"synthetic_01": {"path": "../outside.txt", "format": "text"}}))
            with self.assertRaisesRegex(ValueError, "traversal"):
                iv.ingest(m, l, root, mapping)


class EvalExpansionTests(unittest.TestCase):
    def test_frozen_210_exists(self):
        report = ev.verify()
        self.assertEqual(report["rows"], 210)
        self.assertEqual(report["independent_factual_anchors"], 60)
        self.assertFalse(report["human_gold_certified"])

    def test_paraphrase_coverage_not_independent(self):
        rows = ev.create_rows()
        derived = [r for r in rows if r["kind"] == "factual_paraphrase"]
        self.assertEqual(len(derived), 90)
        self.assertLessEqual(len({r["independent_fact_id"] for r in derived}), 60)

    def test_context_and_uncertainty_count(self):
        rows = ev.create_rows()
        self.assertEqual(sum(r["kind"] == "multiturn_context" for r in rows), 30)
        self.assertEqual(sum("abstention" in r["kind"] for r in rows), 30)


class MixtureTests(unittest.TestCase):
    def test_no_manifest_no_training_ready(self):
        report = mix.plan(1_000_000)
        self.assertFalse(report["training_ready"])
        self.assertTrue(report["global_blockers"])
        self.assertEqual(len(report["scenarios"]), 4)
        self.assertFalse(any(v["feasible_for_unique_byte_budget"] for v in report["scenarios"].values()))

    def test_eval_leakage_blocks(self):
        rows = [make_source("synthetic_02", "pandocs_memory_map", "text")]
        summary = {"by_family": {"pandocs_memory_map":
            {"split": cm.family_split("pandocs_memory_map"), "unique_utf8_bytes": 1000}}}
        report = mix.plan(100, summary, {"pandocs_memory_map": "educational"}, rows)
        self.assertTrue(any("Evaluation-source family" in x for x in report["global_blockers"]))

    def test_nontrain_split_family_blocks(self):
        family = next(f"f{i}" for i in range(1000) if cm.family_split(f"f{i}") != "train")
        rows = [make_source("synthetic_03", family, "text")]
        summary = {"by_family": {family:
            {"split": cm.family_split(family), "unique_utf8_bytes": 1000}}}
        report = mix.plan(100, summary, {family: "educational"}, rows)
        self.assertTrue(any("Validation/test split" in x for x in report["global_blockers"]))


class TokenizerTests(unittest.TestCase):
    def test_eval_fixture_forbidden_as_tokenizer_training(self):
        with self.assertRaisesRegex(ValueError, "evaluation fixture"):
            tok.collect([tok.EVAL])

    def test_source_no_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "training.txt"
            p.write_text("This is test data.")
            link = Path(td) / "linked.txt"
            link.symlink_to(p)
            with self.assertRaisesRegex(ValueError, "symlinked input"):
                tok.collect([link])


if __name__ == "__main__":
    unittest.main()
