"""CPU tests: locked-eval exclusion via the v2 adapter and checkpoint retention."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.t64_quality import train_t64cs as T
from experiments.t64_quality.v2_training_adapter import V2TrainerSamplerAdapter

import torch


def write_family(root: Path, split: str, fam: str, n_docs: int = 6, doc_len: int = 40):
    toks, spans = [], []
    for i in range(n_docs):
        start = len(toks)
        toks += [(7 * i + j) % 100 + 2 for j in range(doc_len)]
        spans.append({"sha256": f"{split}{fam}{i}".ljust(64, "0")[:64], "start": start,
                      "end": len(toks), "assistant_target_tokens": doc_len})
    np.asarray(toks, dtype=np.uint16).tofile(root / f"{split}_{fam}.bin")
    np.ones(len(toks), dtype=np.uint8).tofile(root / f"{split}_{fam}.assistant_mask.bin")
    (root / f"{split}_{fam}.doc_spans.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n")
    return spans


class Tests(unittest.TestCase):
    def test_exclusion_removes_documents_in_train_and_val(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            banned = {"train": {"general": set(), "reasoning": set()},
                      "val": {"general": set(), "reasoning": set()}}
            for split in ("train", "val"):
                for fam in ("general", "reasoning"):
                    sp = write_family(root, split, fam)
                    banned[split][fam].add(sp[2]["sha256"])
            a = V2TrainerSamplerAdapter(root, 16, {"general": 0.9, "reasoning": 0.1}, 0, 128, 1, exclusions=banned)
            for fam in ("general", "reasoning"):
                self.assertEqual(a.exclusion_stats["train"][fam]["documents_excluded"], 1)
                self.assertEqual(a.exclusion_stats["train"][fam]["remaining_documents"], 5)
            x, y, left = a.batch(32, torch.device("cpu"))
            self.assertEqual(x.shape, (32, 16))
            list(a.val_batches("general", 4, 4, torch.device("cpu")))
            self.assertEqual(a.exclusion_stats["val"]["general"]["documents_excluded"], 1)
            # banned doc range [80,120) never sampled
            for _ in range(20):
                x, _, _ = a.batch(32, torch.device("cpu"))
            # tokens of doc index 2 start with (14)%100+2 = 16 and are unique to windows; check sampler spans
            self.assertNotIn((80, 120), a.train.docs["general"])

    def test_missing_audit_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Exception):
                T.load_locked_eval_exclusions(Path(d))

    def test_retention(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for n in (1000, 2000, 3000, 4000, 5000, 10000):
                (p / f"ckpt_step_{n}.pt").write_bytes(b"x")
            (p / "latest.pt").write_bytes(b"x")
            (p / "final.pt").write_bytes(b"x")
            removed = T.prune_checkpoints(p, 4)
            self.assertEqual(sorted(removed), ["ckpt_step_1000.pt", "ckpt_step_2000.pt"])
            left = sorted(f.name for f in p.iterdir())
            self.assertIn("latest.pt", left)
            self.assertIn("final.pt", left)
            self.assertEqual(len([f for f in left if f.startswith("ckpt_step")]), 4)
            self.assertIn("ckpt_step_10000.pt", left)  # numeric, not lexicographic, ordering
            self.assertEqual(T.prune_checkpoints(p, 0), [])

    def test_retention_keeps_explicit_extra_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for n in (1000, 2000, 3000, 4000, 5000, 10000, 20600, 68665):
                (p / f"ckpt_step_{n}.pt").write_bytes(b"x")
            removed = T.prune_checkpoints(p, 2, (20600, 68665))
            left = sorted(f.name for f in p.iterdir())
            self.assertEqual(len(removed), 4)
            self.assertIn("ckpt_step_20600.pt", left)
            self.assertIn("ckpt_step_68665.pt", left)
            self.assertIn("ckpt_step_5000.pt", left)
            self.assertIn("ckpt_step_10000.pt", left)
            self.assertEqual(len([f for f in left if f.startswith("ckpt_step_")]), 4)

    def test_qat_bits(self):
        from experiments.t64_quality.qat_bits_v1 import fake_quantize_tile_bits
        from experiments.t64_quality.model import fake_quantize_tile_int4
        w = torch.randn(16, 128)
        self.assertTrue(torch.equal(fake_quantize_tile_bits(w, 4), fake_quantize_tile_int4(w)))
        q3 = fake_quantize_tile_bits(w, 3).detach()
        for t, o in zip(q3.view(2, 8, 2, 64).permute(0, 2, 1, 3).reshape(-1, 8, 64),
                        w.detach().view(2, 8, 2, 64).permute(0, 2, 1, 3).reshape(-1, 8, 64)):
            codes = torch.round(t / (o.abs().max() / 3))
            self.assertLessEqual(len(set(codes.flatten().tolist())), 8)
            self.assertTrue(codes.min() >= -4 and codes.max() <= 3)
        w.requires_grad_(True)
        fake_quantize_tile_bits(w, 3).sum().backward()
        self.assertTrue(torch.equal(w.grad, torch.ones_like(w)))  # STE


if __name__ == "__main__":
    unittest.main()
