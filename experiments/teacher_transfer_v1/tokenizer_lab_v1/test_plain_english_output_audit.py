#!/usr/bin/env python3
"""Off-console advisory English-first style observation, not a tokenizer veto."""
import json
from pathlib import Path
import tempfile
import unittest
from plain_english_output_audit import violations, style_flags, audit_jsonl

class PlainEnglishOutputTests(unittest.TestCase):
    def test_plain_paragraph(self):
        self.assertEqual(violations("I love the Nintendo 64. It has a fast RSP.\nNow let's talk about games."), [])
    def test_numbers_and_ascii_punctuation(self):
        self.assertEqual(violations("There are 8 MiB of RDRAM, and about 1.5 tokens per second."), [])
    def test_accent(self):
        self.assertIn("non_ascii", violations("The cafe serves café au lait."))
    def test_cjk(self):
        self.assertIn("non_ascii", violations("こんにちは"))
    def test_math_unicode(self):
        self.assertIn("non_ascii", violations("x ≥ 5"))
    def test_emoji(self):
        self.assertIn("non_ascii", violations("Controller 🎮"))
    def test_tab_and_control(self):
        self.assertIn("control_char", violations("Here\tthere"))
    def test_markdown(self):
        self.assertIn("markdown", violations("# Heading\nA paragraph."))
        self.assertIn("markdown", violations("- Bullet\n- Second"))
    def test_html(self):
        self.assertIn("html", violations("<h1>Heading</h1>"))
    def test_url(self):
        self.assertIn("url", violations("See https://example.org/manual"))
    def test_code(self):
        self.assertIn("code_like", violations("def foo():\n  return 1"))
        self.assertIn("markdown", violations("Use \x60print()\x60"))
    def test_json(self):
        self.assertIn("json_object", violations('{"status":"ok"}'))
    def test_no_semantic_english_claim(self):
        self.assertEqual(violations("xyzxyz a1 baz???"), [])
    def test_markup_is_only_an_advisory_style_signal(self):
        self.assertIn("markdown", style_flags("# Markdown heading"))
        self.assertIn("html", style_flags("<think>private channel</think>"))
        # Neither observation is a rejection of vocabulary representability.
        self.assertEqual(violations("<|im_start|>"), [])
    def test_audit_never_claims_tokenizer_rejection_or_coverage(self):
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/"source.jsonl"
            target=Path(root)/"receipt.json"
            source.write_text(json.dumps({"illustrative_reference":"# Hello"})+"\n",encoding="utf8")
            result=audit_jsonl(source,"illustrative_reference",target)
            self.assertEqual(result["advisory_style_flagged_records"],1)
            self.assertIsNone(result["tokenizer_representation_rejections"])
            self.assertFalse(result["tokenizer_coverage_was_tested"])
            self.assertTrue(result["markdown_thinking_and_control_tokens_are_permitted"])
            self.assertEqual(json.loads(target.read_text())["schema"],"t64-english-first-style-observation-v2")

if __name__ == "__main__":
    unittest.main()
