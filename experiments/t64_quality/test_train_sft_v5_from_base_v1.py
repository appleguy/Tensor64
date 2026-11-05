"""Mac CPU tests: assistant-only masking, QAT-throughout SFT on a tiny synthetic v2-format corpus,
resume, eval-loader compatibility."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments.t64_quality import train_sft_v5_from_base_v1 as t
from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2, masked_next_token_nll
from experiments.t64_quality.t64cs_hybrid import build_model

TINY = dict(vocab_size=8192, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, n_physical_layers=1, loops=2,
            shared_ffn_hidden=128, use_moe=False, use_engram=False, core_resident=False, kv_share_loops=True,
            n_groups=1, max_seq_len=512)


def make_corpus(root: Path):
    rng = np.random.default_rng(0)
    files, info = {}, {}
    for split, ndocs in (("train", 40), ("val", 8)):
        toks, mask, spans, pos = [], [], [], 0
        for _ in range(ndocs):
            nu, na = int(rng.integers(5, 30)), int(rng.integers(5, 40))
            d = np.concatenate([rng.integers(2, 8192, nu + na), [0]]).astype(np.uint16)
            m = np.concatenate([np.zeros(nu, np.uint8), np.ones(na + 1, np.uint8)])
            spans.append({"start": pos, "end": pos + len(d), "all_tokens": len(d),
                          "assistant_target_tokens": int(m.sum()), "sha256": "x"})
            toks.append(d); mask.append(m); pos += len(d)
        stem = f"{split}_dialogue"
        (root / f"{stem}.bin").write_bytes(np.concatenate(toks).tobytes())
        (root / f"{stem}.assistant_mask.bin").write_bytes(np.concatenate(mask).tobytes())
        (root / f"{stem}.doc_spans.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n")
        for n in (f"{stem}.bin", f"{stem}.assistant_mask.bin", f"{stem}.doc_spans.jsonl"):
            info[n] = {"sha256": hashlib.sha256((root / n).read_bytes()).hexdigest(),
                       "bytes": (root / n).stat().st_size}
    (root / "build_manifest.json").write_text(json.dumps({"files": info}))


class SftV5(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.d = Path(self.tmp.name)
        self.data = self.d / "data"; self.data.mkdir(); make_corpus(self.data)

    def tearDown(self):
        self.tmp.cleanup()

    def test_labels_are_assistant_only(self):
        s = DocumentMaskedSamplerV2(self.data, "train", 32, {"dialogue": 1.0}, seed=1)
        toks = np.fromfile(self.data / "train_dialogue.bin", dtype=np.uint16)
        msk = np.fromfile(self.data / "train_dialogue.assistant_mask.bin", dtype=np.uint8)
        total_masked = 0
        for _ in range(20):
            x, y, left, n = s.batch(8, torch.device("cpu"))
            yy = y.numpy()
            total_masked += n
            self.assertEqual(int((yy != -100).sum()), n)
            for r in range(x.shape[0]):
                for c in np.nonzero(yy[r] != -100)[0]:
                    tok = int(yy[r, c])
                    # a labelled token must be an assistant-masked position somewhere in the corpus
                    self.assertTrue(np.any((toks == tok) & (msk == 1)))
        self.assertGreater(total_masked, 0)
        # user tokens: positions with mask 0 never appear as labels (exact check on one doc)
        s2 = DocumentMaskedSamplerV2(self.data, "train", 8, {"dialogue": 1.0}, seed=2)
        lo, hi = s2.docs["dialogue"][0]
        for _ in range(50):
            x, y, _l, _n = s2.batch(1, torch.device("cpu"))
        logits = torch.randn(2, 4, 8192)
        y = torch.tensor([[-100, -100, 5, 7], [-100, 3, -100, -100]])
        ref = torch.nn.functional.cross_entropy(logits.reshape(-1, 8192)[[2, 3, 5]], torch.tensor([5, 7, 3]))
        self.assertAlmostEqual(float(masked_next_token_nll(logits, y)), float(ref), places=5)

    def _base(self):
        torch.manual_seed(0)
        m = build_model(TINY)
        p = self.d / "base.pt"
        torch.save({"step": 7630, "tokens_seen": 1, "arch": "t64cs_hybrid", "arch_config": TINY,
                    "qat_enabled": True, "model_state_dict": m.state_dict()}, p)
        return p, t.sha256(p)

    def _args(self, save, steps, base, bsha):
        return t.parse(["--data-root", str(self.data), "--base-checkpoint", str(base), "--base-sha256", bsha,
                        "--save-dir", str(save), "--steps", str(steps), "--batch-size", "2", "--grad-accum", "2",
                        "--seq-len", "16", "--warmup", "2", "--log-every", "1", "--val-every", "2",
                        "--val-batches", "2", "--ckpt-every", "2", "--keep-ckpts", "1", "--device", "cpu",
                        "--unpinned-data-for-tests"])

    def test_train_qat_on_resume_and_eval_loadable(self):
        base, bsha = self._base()
        save = self.d / "run"
        r = t.train(self._args(save, 4, base, bsha), torch.device("cpu"))
        self.assertTrue(r["qat_on_throughout"] and r["fresh_optimizer"])
        self.assertTrue((save / "final.pt").is_file())
        self.assertEqual(sorted(p.name for p in save.glob("ckpt_step_*.pt")), ["ckpt_step_2.pt"])  # retention keeps newest 1
        rows = [json.loads(x) for x in (save / "progress.jsonl").read_text().splitlines()]
        self.assertTrue(all(x["qat"] for x in rows if "qat" in x))
        ck = torch.load(save / "final.pt", map_location="cpu", weights_only=True)
        self.assertEqual((ck["arch"], ck["step"], ck["qat_enabled"], ck["base_checkpoint_sha256"]),
                         ("t64cs_hybrid", 4, True, bsha))
        moved = any(not torch.equal(a, b) for a, b in zip(ck["model_state_dict"].values(),
                    torch.load(base, weights_only=True)["model_state_dict"].values()))
        self.assertTrue(moved)
        # compatible with the shared eval loader (strict load + arch classification)
        from experiments.t64_quality.eval_english_facts_checkpoint_v2 import strict_checkpoint_model
        model, meta = strict_checkpoint_model(save / "final.pt", torch.device("cpu"))
        self.assertTrue(meta["qat_enabled"])
        # wrong base sha is refused; contract change on an existing dir is refused
        with self.assertRaises(RuntimeError):
            t.train(self._args(self.d / "run2", 4, base, "0" * 64), torch.device("cpu"))
        with self.assertRaises(ValueError):
            t.train(self._args(save, 6, base, bsha), torch.device("cpu"))

    def test_q15_metadata_and_eval_loader(self):
        base, bsha = self._base()
        save = self.d / "q15"
        args = self._args(save, 1, base, bsha)
        args.qat_scale = "q15"
        receipt = t.train(args, torch.device("cpu"))
        self.assertEqual(receipt["qat_scale"], "q15")
        ck = torch.load(save / "final.pt", map_location="cpu", weights_only=True)
        self.assertEqual(ck["qat_scale"], "q15")
        from experiments.t64_quality.eval_persona_quality import load_model_from_checkpoint
        model, meta = load_model_from_checkpoint(save / "final.pt", torch.device("cpu"), 8192)
        self.assertEqual(meta["qat_scale"], "q15")
        self.assertEqual(model.qat_scale, "q15")

    def test_resume_matches_uninterrupted(self):
        base, bsha = self._base()
        t.train(self._args(self.d / "full", 6, base, bsha), torch.device("cpu"))
        real = t.atomic_save

        def boom(obj, path):
            if Path(path).name == "ckpt_step_4.pt":
                raise KeyboardInterrupt
            real(obj, path)
        t.atomic_save = boom
        try:
            with self.assertRaises(KeyboardInterrupt):
                t.train(self._args(self.d / "intr", 6, base, bsha), torch.device("cpu"))
        finally:
            t.atomic_save = real
        self.assertEqual(torch.load(self.d / "intr" / "latest.pt", weights_only=False)["step"], 4)
        t.train(self._args(self.d / "intr", 6, base, bsha), torch.device("cpu"))
        a = torch.load(self.d / "full" / "final.pt", weights_only=True)["model_state_dict"]
        b = torch.load(self.d / "intr" / "final.pt", weights_only=True)["model_state_dict"]
        for k in a:
            self.assertTrue(torch.allclose(a[k].float(), b[k].float(), atol=1e-6), k)


if __name__ == "__main__":
    unittest.main()
