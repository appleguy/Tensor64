#!/usr/bin/env python3
"""Off-console surface-only plain-English target contract."""
import unittest
from plain_english_output_audit import violations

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

if __name__ == "__main__":
    unittest.main()
