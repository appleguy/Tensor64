"""HOST numerical/negative tests. No language-quality experiment or CUDA use."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
args, rest = p.parse_known_args()
sys.path.insert(0, str(args.repo))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import numpy as np
import rank_pair_core as core
from experiments.t64_quality.model import fake_quantize_tile_int4 as fq
from experiments.t64_quality import export_tile_bits_v1 as exporter
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(head_rank=192, head_tied_input=False)
        self.head_a = torch.nn.Parameter(torch.randn(512, 192) * .02)
        self.head_b = torch.nn.Parameter(torch.randn(192, 16384) * .02)

    def forward(self, x):
        return x @ fq(self.head_a.t()).t() @ fq(self.head_b.t()).t()


class RankPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(513)
        cls.initial = Head()
        core.initialize_nested_head(cls.initial)

    def test_no_cuda_initialized(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_arch_refuses_tied_or_wrong_vocabulary(self):
        cfg = {"head_rank": 128, "head_tied_input": False, "vocab_size": 16384, "d_model": 512}
        self.assertEqual(core.validate_arch(cfg)["head_rank"], 192)
        for update in ({"head_tied_input": True}, {"head_tied_input": None},
                       {"head_rank": 192}, {"vocab_size": 8192}, {"train_loops_min": 1}):
            with self.assertRaises(ValueError):
                core.validate_arch({**cfg, **update})

    def test_identical_initial_functions_and_learning_capacity(self):
        x = torch.randn(2, 512)
        a, b = copy.deepcopy(self.initial), copy.deepcopy(self.initial)
        core.mask_rank_gradients(a, 128)
        core.mask_rank_gradients(b, 192)
        self.assertTrue(torch.equal(a(x), b(x)))
        for model in (a, b):
            target = torch.tensor([13, 42])
            torch.nn.functional.cross_entropy(model(x), target).backward()
        self.assertEqual(float(a.head_b.grad[128:].abs().sum()), 0)
        self.assertGreater(float(b.head_b.grad[128:].abs().sum()), 0)
        self.assertGreater(float(a.head_b.grad[:128].abs().sum()), 0)
        for model, rank in ((a, 128), (b, 192)):
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4, foreach=False)
            opt.step()
            core.enforce_rank(model, rank)
        self.assertEqual(float(a.head_b[128:].abs().sum()), 0)
        self.assertGreater(float(b.head_b[128:].abs().sum()), 0)

    def test_head_pack_and_trim_are_explicit_host_scope(self):
        for rank, size in ((128, 1089792), (192, 1634688)):
            result = core.head_parity(self.initial.state_dict(), rank, exporter)
            self.assertTrue(result["padded_vs_trimmed_fp32_fake_qat_pass"])
            self.assertFalse(result["n64_q15_accumulator_or_physical_parity_proven"])
            for fmt in ("fp16", "q15"):
                self.assertEqual(sum(result["actual_packed_matrices"][x + "_" + fmt]["bytes"]
                                     for x in ("A", "B")), size)

    def test_live_rank128_tail_refused(self):
        model = copy.deepcopy(self.initial)
        with torch.no_grad():
            model.head_b[128, 0] = 1.
        with self.assertRaises(ValueError):
            core.head_parity(model.state_dict(), 128, exporter)

    def test_deployed_zero_code_is_nibble8(self):
        payload = exporter.pack_tiles(np.zeros((8, 64), dtype=np.float32), 4, "fp16")
        self.assertEqual(payload[:256], bytes([0x88]) * 256)
        decoded = exporter.unpack_tiles(payload, 8, 64, scale_format="fp16")
        self.assertTrue(np.all(decoded == 0))

    def test_bpb_uses_original_bytes_and_excludes_controls(self):
        logits = torch.zeros((1, 3, 16384))
        labels = torch.tensor([[37, 0, -100]])
        r = core.text_and_control_nll(torch, logits, labels, 7)
        self.assertAlmostEqual(r["canonical_token_path_text_bpb"], 2., places=5)
        self.assertEqual(r["ordinary_tokens"], 1)
        self.assertEqual(r["control_tokens"], 1)
        self.assertAlmostEqual(r["control_nats"], math.log(16384), places=5)
        with self.assertRaises(ValueError):
            core.text_and_control_nll(torch, logits, labels, 0)

    def test_state_digest_binds_shape_and_is_order_independent(self):
        a = {"b": torch.arange(4.), "a": torch.ones(3)}
        self.assertEqual(core.state_digest(a), core.state_digest(dict(reversed(list(a.items())))))
        self.assertNotEqual(core.state_digest(a), core.state_digest({**a, "b": torch.arange(4.).reshape(2, 2)}))

    def test_exact_champion_meta_geometry(self):
        cfg_file = args.repo / "experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json"
        cfg = T64CSConfig(**core.validate_arch(json.loads(cfg_file.read_text(encoding="utf-8"))))
        with torch.device("meta"):
            model = T64CSHybrid(cfg)
        self.assertEqual(len(model.blocks), 10)
        self.assertEqual(cfg.n_groups, 5)
        self.assertEqual(cfg.loops, 2)
        self.assertEqual(cfg.num_experts, 10)
        self.assertEqual(cfg.expert_ffn_hidden, 640)
        self.assertEqual(cfg.shared_ffn_hidden, 704)
        self.assertEqual(cfg.head_rank, 192)
        self.assertIsNotNone(model.embedding)
        self.assertIsNotNone(model.engram)
        self.assertFalse(cfg.head_tied_input)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertGreater(sum(p.numel() for p in model.parameters()), 900_000_000)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
