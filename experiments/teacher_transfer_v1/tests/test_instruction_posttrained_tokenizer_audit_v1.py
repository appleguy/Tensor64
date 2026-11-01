#!/usr/bin/env python3
"""Regression and independent readback checks for post-trained teacher maps.

No model loads. Private pinned model metadata supplied by T64_INSTRUCTION_ROOT.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import instruction_posttrained_tokenizer_audit_v1 as audit


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PosttrainedAdapterAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("T64_INSTRUCTION_ROOT"):
            raise unittest.SkipTest("private pinned teacher metadata not supplied")
        cls.root = Path(os.environ["T64_INSTRUCTION_ROOT"])
        cls.student = Path(os.environ["T64_ULTRA_TOKENIZER"])
        cls.receipt_dir = cls.root / "audit-004"
        cls.data = json.loads((cls.receipt_dir / "AUDIT.json").read_text())
        cls.student_vocab = json.loads(cls.student.read_text())
        cls.source = {}
        cls.maps = {}
        for slug, pin in audit.PINS.items():
            cls.source[slug] = json.loads((cls.root / slug / "tokenizer.json").read_text())
            cls.maps[slug] = json.loads(
                (cls.receipt_dir / (slug + "-to-ultra16k-firsthop.json")).read_text()
            )

    def test_official_source_and_exact_student_hashes(self):
        self.assertEqual(sha(self.student), audit.STUDENT_SHA)
        self.assertEqual(self.data["student"]["sha256"], audit.STUDENT_SHA)
        for slug, p in audit.PINS.items():
            self.assertEqual(sha(self.root/slug/"tokenizer.json"), p["sha"])
            self.assertEqual(sha(self.root/slug/"chat_template.jinja"), p["template_sha"])
            self.assertEqual(self.maps[slug]["source_sha256"],p["sha"])
            self.assertEqual(self.maps[slug]["student_sha256"],audit.STUDENT_SHA)

    def test_entire_native_output_width_and_explicit_specials(self):
        for slug, p in audit.PINS.items():
            with self.subTest(teacher=slug):
                src = self.source[slug]
                m = self.maps[slug]
                ids = m["source_to_student_or_residual"]
                self.assertEqual(len(ids),p["output_width"])
                self.assertEqual(set(ids).issubset(set(range(audit.STUDENT_WIDTH+1))), True)
                self.assertNotIn(1,ids)
                self.assertEqual(ids[p["eos_id"]], 0)
                self.assertEqual(m["source_config_eos"],p["model_eos_id"])
                self.assertEqual(m["source_chat_eot"],p["eos_id"])
                added = {x["id"] for x in src["added_tokens"]}
                for sid in added-{p["eos_id"]}:
                    self.assertEqual(ids[sid], audit.STUDENT_WIDTH)
                self.assertEqual(ids.count(audit.STUDENT_WIDTH),
                                 self.data["models"][slug]["map_stats"]["explicit_residual_ids"])
                self.assertEqual(self.data["models"][slug]["map_stats"]["byte_prefix_miss"], 0)

    def test_canonical_prefix_bytes_independently(self):
        # Independent decoder and prefix condition, without calling production trie.
        decoder = audit.byte.bytelevel_decoder()
        student_bytes = {
            tid: bytes(decoder[ch] for ch in piece)
            for piece,tid in self.student_vocab["model"]["vocab"].items()
            if tid not in (0,1)
        }
        for slug, source in self.source.items():
            with self.subTest(teacher=slug):
                ids = self.maps[slug]["source_to_student_or_residual"]
                checked = 0
                special_ids = {x["id"] for x in source["added_tokens"]}
                for piece, sid in source["model"]["vocab"].items():
                    if sid in special_ids:
                        continue
                    dst = ids[sid]
                    self.assertLess(dst, audit.STUDENT_WIDTH)
                    raw = bytes(decoder[ch] for ch in piece)
                    self.assertTrue(raw.startswith(student_bytes[dst]))
                    checked += 1
                self.assertGreater(checked, 120_000)

    def test_synthetic_mass_and_valid_eot_chat_prefix(self):
        for slug, info in self.data["models"].items():
            with self.subTest(teacher=slug):
                met = info["synthetic_full_logit_test"]
                self.assertEqual(met["source_logits_kind"],
                                 "DETERMINISTIC_SYNTHETIC_NOT_MODEL")
                self.assertAlmostEqual(met["full_mass"],1.0,places=9)
                self.assertEqual(met["student_pad_mass"],0)
                self.assertGreater(met["student_eos_mass"],0)
                self.assertEqual(len(info["prefix_and_eos_diagnostics"]),4)
                for row in info["prefix_and_eos_diagnostics"]:
                    self.assertTrue(row["native_chat_eot_verified"])
                    self.assertTrue(row["native_template_prefix_is_full_response_prefix"])
                    self.assertLessEqual(row["byte_exact_shared_endpoints"],row["student_endpoints"])
                    self.assertGreater(row["byte_exact_shared_endpoints"],0)

    def test_fail_closed_existing_output_and_wrong_student(self):
        with self.assertRaises(FileExistsError):
            audit.run(self.root,self.student,self.receipt_dir)
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp)/"student.json"
            wrong.write_bytes(self.student.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                audit.run(self.root,wrong,Path(tmp)/"new-audit")
            self.assertFalse((Path(tmp)/"new-audit").exists())

    def test_base_lfm_tokenizer_not_eligible(self):
        historical = self.root/"lfm-base-historical/tokenizer.json"
        self.assertTrue(historical.is_file())
        self.assertNotEqual(sha(historical), audit.PINS["lfm-post"]["sha"])
        base = json.loads(historical.read_text())
        post = self.source["lfm-post"]
        self.assertEqual(base["model"]["vocab"],post["model"]["vocab"])
        self.assertEqual(base["model"]["merges"],post["model"]["merges"])
        self.assertEqual(base["added_tokens"],post["added_tokens"])
        self.assertNotEqual(base["pre_tokenizer"],post["pre_tokenizer"])
        self.assertEqual(len(post["model"]["vocab"]),124_893)


if __name__ == "__main__":
    unittest.main()
