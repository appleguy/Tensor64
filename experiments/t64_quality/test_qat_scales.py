"""CPU numerical/storage contract for opt-in deployed-scale QAT."""
import copy
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from experiments.t64_quality.model import fake_quantize_tile_int4 as fq
from experiments.t64_quality.qat_scales import Q15ScaleStats, q15_tile_scale
from experiments.t64_quality.engram_v2 import fake_quant_rows
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from scripts import export_cdb3_x5v6_v1 as ex


def tiny_config():
    return T64CSConfig(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2,
                       head_dim=16, n_groups=1, n_physical_layers=1, loops=2,
                       shared_ffn_hidden=128, num_experts=2, expert_ffn_hidden=64,
                       core_resident=False, route_mode="per_layer", max_seq_len=32,
                       use_engram=False, engram_v2=dict(orders=[2, 3], heads=2,
                       d_head=16, rows=[17, 29], table_bits=8))


class QATScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_fp32_is_bit_identical_to_legacy_and_identity_gradient(self):
        torch.manual_seed(4)
        for cols in (64, 128, 96):
            w = (torch.randn(16, cols) * 0.02).requires_grad_()
            padded = F.pad(w, (0, (-cols) % 64))
            t = padded.view(2, 8, -1, 64).permute(0, 2, 1, 3)
            s = (t.abs().amax(dim=(-2, -1), keepdim=True) / 7).clamp_min(1e-8)
            q = (t / s).round().clamp(-8, 7) * s
            legacy = (t + (q - t).detach()).permute(0, 2, 1, 3).contiguous().view(16, -1)[:, :cols]
            self.assertTrue(torch.equal(fq(w), legacy))
            self.assertTrue(torch.equal(fq(w, scale_mode="fp32"), legacy))
            fq(w).sum().backward()
            self.assertTrue(torch.equal(w.grad, torch.ones_like(w)))

    def test_q15_equals_independent_record_decode_with_identity_gradient(self):
        torch.manual_seed(83)
        w = (torch.randn(16, 128) * 0.02).requires_grad_()
        c, s, _ = ex.quantize_matrix(w)
        actual = fq(w, scale_mode="q15")
        self.assertTrue(torch.equal(actual, ex.dequantize_matrix(c, s, w.shape)))
        gradient = torch.randn_like(w)
        actual.backward(gradient)
        self.assertTrue(torch.equal(w.grad, gradient))
        self.assertFalse(torch.equal(fq(w), actual))

    def test_floor_ties_upper_bound_and_clamp_metric(self):
        stats = Q15ScaleStats()
        stats.reset()
        values = torch.tensor([0, 0.5, 1.5, 2.5, 32767, 32767.5, 40000]) / 32768
        self.assertEqual((q15_tile_scale(values, stats=stats) * 32768).tolist(),
                         [1, 1, 2, 2, 32767, 32767, 32767])
        self.assertEqual(int(stats.clamped), 2)
        self.assertEqual(stats.tiles, 7)
        with self.assertRaisesRegex(ValueError, "signed Q0.15"):
            q15_tile_scale(values, strict=True)
        for maximum in (0, 1e-10, 7 / 32768, 7 * 32767 / 32768):
            w = torch.zeros(8, 64)
            w[0, 0] = maximum
            c, s, _ = ex.quantize_matrix(w)
            self.assertTrue(torch.equal(fq(w, scale_mode="q15"), ex.dequantize_matrix(c, s, w.shape)))
        self.assertEqual(struct.unpack(">H", ex.quantize_matrix(torch.zeros(8, 64))[1])[0], 1)

    def test_partial_columns_pad_only_in_qat(self):
        w = torch.randn(8, 96) * 0.02
        self.assertTrue(torch.equal(fq(w, scale_mode="q15"),
                                   fq(F.pad(w, (0, 32)), scale_mode="q15")[:, :96]))
        with self.assertRaisesRegex(ValueError, "full 8x64"):
            ex.quantize_matrix(w)

    def test_stored_engram_rows_match_all_bits_and_floor(self):
        torch.manual_seed(11)
        w = torch.randn(17, 64) * 0.02
        w[0].zero_()
        w[1].fill_(1e-10)
        for bits in (4, 8):
            a = w.clone().requires_grad_()
            blob, _ = ex.pack_table(a, bits)
            actual = fake_quant_rows(a, bits, stored_scale=True)
            self.assertTrue(torch.equal(actual, ex.unpack_table(blob, a.shape, bits)))
            actual.sum().backward()
            self.assertTrue(torch.equal(a.grad, torch.ones_like(a)))

    def test_per_model_mode_stats_cloud_copy_and_loop_cache(self):
        from dataclasses import asdict, fields
        from experiments.cloud_probe import t64cs_hybrid as cloud
        from experiments.t64_quality.kernel_optimizations import apply_optimizations
        torch.manual_seed(9)
        model = T64CSHybrid(tiny_config()).eval()
        model.enable_qat()
        old = copy.deepcopy(model)
        ids = torch.tensor([[2, 17, 33, 91]])
        with torch.no_grad():
            baseline = old(ids)[0]
            old.set_qat_scale("fp32")
            self.assertTrue(torch.equal(baseline, old(ids)[0]))
            model.set_qat_scale("q15")
            expected = model(ids)[0]
            self.assertEqual(model.last_stats["qat_q15_clamped_tiles"], 0)
            self.assertGreater(model.last_stats["qat_q15_tile_evaluations"], 0)
            self.assertTrue(torch.equal(baseline, old(ids)[0]))  # no process-global patch
            cloud_keys = {f.name for f in fields(cloud.T64CSConfig)}
            other = cloud.T64CSHybrid(cloud.T64CSConfig(**{k: v for k, v in asdict(model.cfg).items()
                                                         if k in cloud_keys})).eval()
            other.load_state_dict(model.state_dict(), strict=True)
            other.enable_qat()
            other.set_qat_scale("q15")
            self.assertTrue(torch.equal(expected, other(ids)[0]))
            apply_optimizations(model, model.cfg, ["qat_loop_cache"])
            torch.testing.assert_close(expected, model(ids)[0], rtol=0, atol=1e-6)
            model.embedding.weight.fill_(8)
            model(ids)
            self.assertGreater(model.last_stats["qat_q15_clamped_tiles"], 0)

    def test_q15_fast_model_logits_gradients_stats_and_fp32_isolation(self):
        from experiments.t64_quality.kernel_optimizations import apply_optimizations
        from experiments.t64_quality import triton_q15
        torch.manual_seed(1996)
        reference = T64CSHybrid(tiny_config()).train()
        reference.enable_qat()
        reference.set_qat_scale("q15")
        accelerated = copy.deepcopy(reference)
        fp32 = copy.deepcopy(reference)
        fp32.set_qat_scale("fp32")
        fp32_quantizer = getattr(fp32, "_qat_quantize", None)
        # Actual forward/backward must use both hooks while retaining baseline
        # loop caches, dispatch and Q15 telemetry, including upper clamps.
        with torch.no_grad():
            reference.embedding.weight[0].fill_(8)
            accelerated.embedding.weight[0].fill_(8)
        with patch.object(triton_q15, "triton_fake_quant_tile_q15", wraps=triton_q15.triton_fake_quant_tile_q15) as two, \
             patch.object(triton_q15, "triton_fq_stacked_q15", wraps=triton_q15.triton_fq_stacked_q15) as three:
            apply_optimizations(reference, reference.cfg, ["qat_loop_cache"])
            context = apply_optimizations(accelerated, accelerated.cfg, ["qat_fast"])
            self.assertEqual(context["qat_quantizer"], "triton_q15")
            ids = torch.tensor([[2, 17, 33, 91]])
            expected = reference(ids)[0]
            actual = accelerated(ids)[0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            self.assertEqual(reference.last_stats["qat_q15_clamped_tiles"], accelerated.last_stats["qat_q15_clamped_tiles"])
            self.assertEqual(reference.last_stats["qat_q15_tile_evaluations"], accelerated.last_stats["qat_q15_tile_evaluations"])
            self.assertGreater(accelerated.last_stats["qat_q15_clamped_tiles"], 0)
            expected.square().mean().backward()
            actual.square().mean().backward()
            for (name, a), (_, b) in zip(reference.named_parameters(), accelerated.named_parameters()):
                if a.grad is not None:
                    torch.testing.assert_close(b.grad, a.grad, rtol=1e-5, atol=1e-6, msg=name)
            self.assertGreater(two.call_count, 0)
            self.assertGreater(three.call_count, 0)
        self.assertIs(getattr(fp32, "_qat_quantize", None), fp32_quantizer)
        self.assertFalse(hasattr(fp32.blocks[0].experts, "_opt_fq_stacked_scale"))

    def test_export_metadata_gate(self):
        with self.assertRaisesRegex(ValueError, "--allow-scale-gap"):
            ex.checkpoint_scale_mode({"qat_scale": "fp32"})
        with self.assertWarnsRegex(RuntimeWarning, "SCALE GAP"):
            self.assertEqual(ex.checkpoint_scale_mode({"qat_scale": "fp32"}, allow_scale_gap=True), "fp32")
        self.assertEqual(ex.checkpoint_scale_mode({"qat_scale": "q15"}), "q15")
        with self.assertWarnsRegex(RuntimeWarning, "UNKNOWN"):
            self.assertIsNone(ex.checkpoint_scale_mode({}))

    def test_both_trainers_record_selected_mode(self):
        from experiments.t64_quality import test_train_t64cs_accum_ramp_v1 as harness
        from experiments.t64_quality import train_t64cs as local
        from experiments.cloud_probe import train_t64cs as cloud
        for trainer in (local, cloud):
            with self.subTest(trainer=trainer.__name__), tempfile.TemporaryDirectory(
                    dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as d, patch.object(harness, "trainer", trainer):
                root = Path(d)
                harness.run(root, "q15", ["--steps", "1", "--qat-scale", "q15", "--qat-start-frac", "0"])
                ck = torch.load(root / "q15" / "final.pt", map_location="cpu", weights_only=False)
                self.assertEqual(ck["qat_scale"], "q15")
                self.assertTrue(ck["qat_enabled"])


if __name__ == "__main__":
    unittest.main()
