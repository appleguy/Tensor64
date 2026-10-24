"""Fast isolated tests for check_docs_links; no dependency on Tick/SimPy."""
import tempfile
import unittest
from pathlib import Path

from check_docs_links import missing_links, targets

class LinkCheckerTests(unittest.TestCase):
    def test_targets_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            notes = docs / "research_notes"
            notes.mkdir(parents=True)
            (docs / "ok.md").write_text("present")
            (notes / "existing.md").write_text("present")
            (docs / "a.md").write_text(
                "[good](ok.md#title)\n"
                "[note](research_notes/existing.md)\n"
                "![missing](missing.png)\n"
                "[reference]: absent.md\n"
                "[remote](https://example.org/no)\n"
                "[anchor](#local)\n"
                "```md\n[code](not-a-link.md)\n```\n"
                "`[inline](also-not-a-link.md)`\n"
            )
            count, checked, missing = missing_links(root)
            self.assertEqual(count, 3)
            self.assertEqual(checked, 4)
            self.assertEqual([(m["line"], m["target"]) for m in missing],
                             [(3, "missing.png"), (4, "absent.md")])

    def test_html_percent_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "has space.md").write_text("ok")
            (docs / "test.md").write_text('<a href="has%20space.md">yes</a>\n'
                                         '<img src="no.png">\n')
            _, checked, broken = missing_links(root)
            self.assertEqual(checked, 2)
            self.assertEqual([x["target"] for x in broken], ["no.png"])

if __name__ == "__main__":
    unittest.main()
