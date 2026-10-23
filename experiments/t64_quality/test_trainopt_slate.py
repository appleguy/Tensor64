"""CPU regression contracts for the post-audit optimization slate."""
import copy
from dataclasses import asdict
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from experiments.t64_quality import kernel_optimizations as K, t64cs_hybrid as H
from experiments.t64_quality.test_kernel_optimizations import _tiny_a2_cfg


class TestAuditBlockers(unittest.TestCase):
    def test_qat_cache_does_not_enable_compact_dispatch(self):
        cfg = _tiny_a2_cfg()
        model = H.T64CSHybrid(cfg)
        K.apply_optimizations(model, cfg, ["qat_loop_cache"])
        pool = model.blocks[0].experts
        with mock.patch.object(K, "moe_forward_compact", side_effect=AssertionError("silent compact override")):
            pool(torch.randn(8, 64), torch.zeros(8, 1, dtype=torch.long), torch.ones(8, 1), 8, qat=True)

    def test_sparse_adam_compile_uses_functional_fallback(self):
        cfg = _tiny_a2_cfg()
        model = H.T64CSHybrid(cfg)
        K.apply_optimizations(model, cfg, ["engram_sparse_adam"], compile_mode="model")

    def test_cpu_inductor_sparse_embedding_gradient_parity(self):
        # Integration owner's 2.3.1 result is version/backend-specific evidence.
        # Exercise our protected entry point with the installed Torch version.
        torch.manual_seed(1997)
        reference = torch.randn(101, 16, requires_grad=True)
        candidate = reference.detach().clone().requires_grad_(True)
        compiled = torch.compile(K.inplace_grad_embedding, backend="inductor", fullgraph=True)
        for _ in range(3):
            indices = torch.randint(8, (2, 16))
            F.embedding(indices, reference).square().mean().backward()
            compiled(indices, candidate).square().mean().backward()
        torch.testing.assert_close(reference.grad, candidate.grad, atol=2e-7, rtol=1e-6)

    def test_direct_compiled_embedding_has_functional_gradients(self):
        # AOT eager exercises functional backward capture without a GPU/compiler toolchain.
        idx = torch.tensor([1, 1, 4, 7])
        ref = torch.randn(11, 8, requires_grad=True)
        opt = ref.detach().clone().requires_grad_(True)
        F.embedding(idx, ref).square().sum().backward()
        fn = torch.compile(K.inplace_grad_embedding, backend="aot_eager", fullgraph=True)
        fn(idx, opt).square().sum().backward()
        torch.testing.assert_close(opt.grad, ref.grad, atol=1e-6, rtol=1e-6)


class TestSlateParity(unittest.TestCase):
    def test_real_trainer_flags_flush_before_checkpoint(self):
        from experiments.t64_quality import test_train_t64cs_accum_ramp_v1 as fixture
        arch = asdict(_tiny_a2_cfg(n_groups=1, n_physical_layers=1, loops_per_group=(2,), moe_telemetry=False))
        arch.pop("vocab_size"); arch.pop("max_seq_len")
        common = ["--steps", "3", "--grad-accum", "2", "--log-every", "2", "--qat-start-frac", "0.0", "--moe-dispatch", "static"]
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(fixture, "ARCH", arch):
            root = Path(temporary)
            fixture.run(root, "reference", common)
            fixture.run(root, "optimized", common + ["--engram-defer-scatter", "--pinned-prefetch", "--qat-loop-cache",
                        "--engram-vector-hash", "--engram-pack-projections", "--moe-fast", "compact", "--pack-projections",
                        "--defer-telemetry", "--fused-ce", "chunked"])
            a = torch.load(root / "reference" / "latest.pt", weights_only=False)
            b = torch.load(root / "optimized" / "latest.pt", weights_only=False)
            self.assertEqual(a["step"], b["step"])
            for name, parameter in a["model_state_dict"].items():
                torch.testing.assert_close(parameter, b["model_state_dict"][name], atol=2e-5, rtol=2e-4, msg=name)

    def test_flags_reject_typos_conflicts_and_compile_caches(self):
        for flags in (["qat_fst"], ["engram_sparse_adam", "engram_defer_scatter"],
                      ["moe_fast_compact", "moe_grouped_mm"]):
            with self.assertRaises(ValueError):
                K.validate_flags(flags)
        for flag in ("qat_loop_cache", "qat_fast", "engram_defer_scatter"):
            with self.assertRaisesRegex(ValueError, "compile"):
                K.validate_flags([flag], "model")

    def test_vectorized_hash_exact_with_duplicate_and_short_context(self):
        from experiments.t64_quality.engram_v2 import EngramV2, engram_v2_indices
        from experiments.t64_quality.triton_kernels_v1 import vectorized_engram_v2_indices
        for seed in (0, 1997):
            eng = EngramV2(64, 256, dict(orders=[2, 3, 4], heads=4, d_head=16, rows=[257, 263, 269], seed=seed))
            for left in (None, torch.tensor([[1], [255]]), torch.tensor([[3, 5, 8], [7, 9, 11]])):
                ids = torch.tensor([[1, 1, 1, 255], [255, 0, 255, 0]])
                ref = engram_v2_indices(ids, eng.orders, eng.heads, eng.rows, eng.sentinel, left, seed)
                got = vectorized_engram_v2_indices(eng, ids, left)
                self.assertTrue(torch.equal(got, torch.stack([x for per in ref for x in per])))

    def test_each_flag_multistep_loss_gradient_and_adamw_parity(self):
        # Nonzero value projection exposes table gradients on the first step.
        flags_to_test = [
            ["engram_defer_scatter"], ["engram_sparse_adam"], ["engram_vector_hash"],
            ["engram_pack_projections"], ["pack_projections"], ["qat_loop_cache"],
            ["qat_fast"], ["moe_grouped_mm"], ["moe_fast_compact"], ["moe_triton"],
            ["engram_fast"], ["defer_telemetry"], ["sdpa_enable_gqa"],
            ["engram_defer_scatter", "engram_fast", "qat_loop_cache", "pack_projections", "moe_fast_compact", "defer_telemetry"],
        ]
        for flags in flags_to_test:
            with self.subTest(flags=flags):
                torch.manual_seed(123)
                cfg = _tiny_a2_cfg(n_groups=1, n_physical_layers=1, loops_per_group=(2,), moe_telemetry=False)
                ref = H.T64CSHybrid(cfg)
                ref.engram.v_proj.weight.data.normal_(std=0.02)
                ref.blocks[0].experts.dispatch_mode = "static"
                opt = copy.deepcopy(ref)
                ctx = K.apply_optimizations(opt, opt.cfg, flags)
                # Applying an optimization must not mutate baseline module functions.
                self.assertFalse(hasattr(ref.blocks[0].attn, "_opt_attention"))
                self.assertEqual(list(ref.state_dict()), list(opt.state_dict()))
                optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (ref, opt)]
                for step in range(3):
                    for m, optimizer in zip((ref, opt), optimizers):
                        m.enable_qat(step != 0)
                        optimizer.zero_grad(set_to_none=True)
                    for micro in range(2):
                        ids = torch.randint(0, cfg.vocab_size, (2, 8))
                        targets = torch.randint(0, cfg.vocab_size, (2, 8))
                        targets[0, 0] = -100
                        losses = []
                        for m in (ref, opt):
                            m.collect_stats = step == 1 and micro == 1
                            m.engram.collect_stats = m.collect_stats
                            logits, aux = m(ids)
                            loss = (F.cross_entropy(logits.float().flatten(0, 1), targets.flatten()) + 0.01 * aux) / 2
                            losses.append(loss.detach())
                            loss.backward()
                        torch.testing.assert_close(*losses, atol=1e-5, rtol=1e-5)
                    if "flush_grads" in ctx:
                        ctx["flush_grads"]()
                    for (name, a), (other, b) in zip(ref.named_parameters(), opt.named_parameters()):
                        self.assertEqual(name, other)
                        self.assertEqual(a.grad is None, b.grad is None, name)
                        if a.grad is not None:
                            torch.testing.assert_close(a.grad, b.grad, atol=1e-4, rtol=1e-4, msg=name)
                    for m, optimizer in zip((ref, opt), optimizers):
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        optimizer.step()
                    for a, b in zip(ref.parameters(), opt.parameters()):
                        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
                for i in range(len(ref.engram.tables)):
                    self.assertTrue(torch.equal(getattr(ref.engram, f"touched{i}"), getattr(opt.engram, f"touched{i}")))

    def test_pinned_prefetch_cpu_exact_draw_order_and_gradients(self):
        from experiments.t64_quality.pinned_prefetch import prefetch_batches
        generator = torch.Generator().manual_seed(91)
        batches = [(torch.randn(3, 4, generator=generator),) for _ in range(5)]
        draws = iter(batches)
        got = list(prefetch_batches(lambda: next(draws), 4, torch.device("cpu")))
        for reference, transferred in zip(batches, got):
            self.assertTrue(torch.equal(reference[0], transferred[0]))
            a = torch.ones(4, 2, requires_grad=True)
            b = a.detach().clone().requires_grad_(True)
            la, lb = (reference[0] @ a).square().mean(), (transferred[0] @ b).square().mean()
            la.backward(); lb.backward()
            self.assertTrue(torch.equal(la, lb))
            self.assertTrue(torch.equal(a.grad, b.grad))
        self.assertIs(next(draws), batches[4])  # no consumption across the step boundary


if __name__ == "__main__":
    unittest.main()
