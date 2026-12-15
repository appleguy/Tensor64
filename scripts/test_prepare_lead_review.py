"""No fleet dependencies, no network. Run from the checkout with python3 -B scripts/test_prepare_lead_review.py."""
import json
from pathlib import Path
import tempfile
import unittest

from prepare_lead_review import PROMPTS, digest, prepare


class Preparation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        self.src.mkdir()
        self.spec = self.root / "brief.md"
        self.spec.write_text("Trace one state change.")
        self.manifest = self.root / "sums"
        self.input = self.src / "entry.py"
        self.input.write_text("x = 'watermelon'\n")
        (self.src / "unlisted").write_text("exclude-me")
        self.manifest.write_text(f"{digest(self.input.read_bytes())}  ./entry.py\n")

    def generate(self, mode, name="review"):
        return prepare(self.spec, self.root / name, mode, self.src, self.manifest)

    def test_local_default_and_version(self):
        meta = self.generate("local")
        body = (self.root / "review/TASK.md").read_bytes()
        self.assertEqual(meta["task_sha256"], digest(body))
        self.assertEqual(meta["template"], (PROMPTS/"CURRENT").read_text().strip())
        self.assertIn((PROMPTS/meta["template"]).read_bytes(), body)
        self.assertNotIn(b"watermelon", body)
        self.assertNotIn(b"exclude-me", body)
        self.assertEqual(json.loads((self.root / "review/request.json").read_bytes()), meta)

    def test_inline_deterministic(self):
        a = self.generate("inline")
        self.assertEqual(a, self.generate("inline", "repeat"))
        body = (self.root / "review/TASK.md").read_bytes()
        self.assertIn(self.input.read_bytes(), body)
        self.assertIn(a["snapshot"]["files"][0]["marker"].encode(), body)
        self.assertNotIn(b"exclude-me", body)
        self.assertNotIn(str(self.root).encode(), body)

    def test_design(self):
        a = prepare(self.spec, self.root / "note", "design")
        self.assertNotIn("snapshot", a)
        with self.assertRaises(ValueError):
            self.generate("design")

    def test_drift_before_write(self):
        self.input.write_text("x = 3")
        with self.assertRaises(ValueError):
            self.generate("local")
        self.assertFalse((self.root/"review").exists())

    def test_repeated_paths(self):
        self.manifest.write_text(self.manifest.read_text()*2)
        with self.assertRaises(ValueError):
            self.generate("inline")

    def test_bad_list(self):
        (self.src/"link").symlink_to(self.input)
        for path in ("../brief.md",str(self.input),"link"):
            self.manifest.write_text(f"{digest(self.input.read_bytes())}  {path}\n")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.generate("inline")

    def test_preserve_prior_request(self):
        self.generate("local")
        with self.assertRaises(FileExistsError):
            self.generate("inline")

    def test_pinned_version_and_no_empty_review(self):
        a=prepare(self.spec,self.root/"first","design",version="reviewer-v1.md")
        self.assertEqual(a["template_sha256"],digest((PROMPTS/"reviewer-v1.md").read_bytes()))
        self.manifest.write_text("")
        with self.assertRaises(ValueError):
            self.generate("local")


if __name__=="__main__":
    unittest.main()
