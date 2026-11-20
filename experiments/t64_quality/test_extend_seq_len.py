"""check_arch_resume: exact match by default; --extend-seq-len-on-resume allows only a larger max_seq_len."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments.t64_quality.train_t64cs_d640 import check_arch_resume, resolve_arch_overrides


def prov(text, vocab=8192, max_len=512):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.json"
        p.write_text(text)
        return resolve_arch_overrides(None, p, vocab, max_len)[1]


BASE = {"d_model": 640, "n_groups": 5}


class TestExtendSeqLen(unittest.TestCase):
    def setUp(self):
        self.s512 = prov(json.dumps({**BASE, "max_seq_len": 512}), max_len=512)
        self.s1024 = prov(json.dumps({**BASE, "max_seq_len": 1024}), max_len=1024)

    def test_default_refuses_length_change(self):
        with self.assertRaises(ValueError):
            check_arch_resume(self.s512, self.s1024)

    def test_default_accepts_identical(self):
        check_arch_resume(self.s512, prov(json.dumps({**BASE, "max_seq_len": 512}), max_len=512))

    def test_extension_accepts_longer(self):
        check_arch_resume(self.s512, self.s1024, extend_seq_len=True)

    def test_extension_refuses_shorter(self):
        with self.assertRaises(ValueError):
            check_arch_resume(self.s1024, self.s512, extend_seq_len=True)

    def test_extension_refuses_other_change(self):
        other = prov(json.dumps({**BASE, "n_groups": 6, "max_seq_len": 1024}), max_len=1024)
        with self.assertRaises(ValueError):
            check_arch_resume(self.s512, other, extend_seq_len=True)

    def test_extension_refuses_vocab_change(self):
        v = prov(json.dumps({**BASE, "max_seq_len": 1024}), vocab=4096, max_len=1024)
        with self.assertRaises(ValueError):
            check_arch_resume(self.s512, v, extend_seq_len=True)

    def test_extension_accepts_old_checkpoint_without_injected(self):
        old = {k: self.s512[k] for k in ("design_sha256", "runtime_override_sha256")}
        check_arch_resume(old, self.s1024, extend_seq_len=True)

    def test_extension_old_checkpoint_still_refuses_other_change(self):
        old = {k: self.s512[k] for k in ("design_sha256", "runtime_override_sha256")}
        other = prov(json.dumps({**BASE, "n_groups": 6, "max_seq_len": 1024}), max_len=1024)
        with self.assertRaises(ValueError):
            check_arch_resume(old, other, extend_seq_len=True)


if __name__ == "__main__":
    unittest.main()
