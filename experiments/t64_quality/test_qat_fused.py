"""CPU parity for opt-in --qat-fused (forward + backward <=1e-5, default-off, fail-closed)."""
import re
import unittest
from pathlib import Path

import torch

from experiments.t64_quality.model import fake_quantize_tile_int4 as ref
from experiments.t64_quality.qat_fused import enable, fused_fake_quantize_tile_int4 as fused
from experiments.t64_quality.qat_scales import Q15ScaleStats
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, _fq_stacked

TOL = 1e-5
TRAIN = Path(__file__).with_name("train_t64cs_d640.py")


def cases():
    g = torch.Generator().manual_seed(1234)
    out = {
        "d640_attn": torch.randn(640, 640, generator=g) * 0.05,
        "d640_ffn_up": torch.randn(1792, 640, generator=g) * 0.05,
        "partial_cols_672": torch.randn(640, 672, generator=g) * 0.05,
        "zeros": torch.zeros(16, 128),
        "tiny": torch.full((16, 64), 1e-12),
        "huge": torch.randn(16, 128, generator=g) * 1e4,
        "saturated_q15": torch.full((8, 64), 40000.0),  # scale > 32767/32768 -> Q15 cap
        "one_outlier": torch.cat([torch.randn(8, 63, generator=g) * 1e-3, torch.full((8, 1), 7.0)], 1),
    }
    # tie cases: x/scale lands exactly on .5 after the outlier fixes scale = 1.0 (max 7)
    tie = torch.zeros(8, 64)
    tie[0, 0] = 7.0
    tie[0, 1:9] = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -7.5, 6.5])
    out["ties"] = tie
    return out


class QatFusedParity(unittest.TestCase):
    def check(self, w, mode):
        a = w.clone().requires_grad_(True)
        b = w.clone().requires_grad_(True)
        gen = torch.Generator().manual_seed(7)
        gup = torch.randn(w.shape, generator=gen)
        sr, sf = Q15ScaleStats(), Q15ScaleStats()
        yr = ref(a, scale_mode=mode, stats=sr if mode == "q15" else None)
        yf = fused(b, scale_mode=mode, stats=sf if mode == "q15" else None)
        (yr * gup).sum().backward()
        (yf * gup).sum().backward()
        self.assertEqual(yr.shape, yf.shape)
        self.assertLessEqual((yr - yf).abs().max().item(), TOL)
        self.assertLessEqual((a.grad - b.grad).abs().max().item(), TOL)
        if mode == "q15":
            self.assertEqual(int(sr.clamped), int(sf.clamped))
            self.assertEqual(sr.tiles, sf.tiles)

    def test_parity_all_cases_both_scales(self):
        for name, w in cases().items():
            for mode in ("fp32", "q15"):
                with self.subTest(case=name, mode=mode):
                    self.check(w, mode)

    def test_bf16_input(self):
        w = (torch.randn(64, 128, generator=torch.Generator().manual_seed(3)) * 0.1).bfloat16()
        for mode in ("fp32", "q15"):
            a = w.clone().requires_grad_(True)
            b = w.clone().requires_grad_(True)
            yr, yf = ref(a, scale_mode=mode), fused(b, scale_mode=mode)
            self.assertEqual(yr.dtype, yf.dtype)
            yr.float().sum().backward(); yf.float().sum().backward()
            self.assertEqual(b.grad.dtype, torch.bfloat16)
            self.assertLessEqual((yr.float() - yf.float()).abs().max().item(), TOL)
            self.assertLessEqual((a.grad.float() - b.grad.float()).abs().max().item(), TOL)

    def test_stacked_experts(self):
        w = torch.randn(3, 128, 64, generator=torch.Generator().manual_seed(5)) * 0.05
        for mode in ("fp32", "q15"):
            r = _fq_stacked(w, lambda x: ref(x, scale_mode=mode))
            f = _fq_stacked(w, lambda x: fused(x, scale_mode=mode))
            self.assertLessEqual((r - f).abs().max().item(), TOL)

    def test_invalid_fail_closed(self):
        w = torch.randn(8, 64)
        with self.assertRaises(ValueError): fused(w, scale_mode="bogus")
        with self.assertRaises(ValueError): fused(w, tile_rows=4)
        with self.assertRaises(ValueError): fused(torch.randn(2, 8, 64))
        with self.assertRaises(AssertionError): fused(torch.randn(7, 64))
        m = T64CSHybrid(tiny_config())
        with self.assertRaises(ValueError): enable(m, "q15", 4)  # stats not installed yet
        with self.assertRaises(ValueError): enable(m, "fp32", 3)
        with self.assertRaises(ValueError): enable(m, "nope", 4)

    def test_model_end_to_end_and_default_untouched(self):
        for mode in ("fp32", "q15"):
            torch.manual_seed(0)
            base = T64CSHybrid(tiny_config())
            base.set_qat_scale(mode)
            opt = T64CSHybrid(tiny_config())
            opt.load_state_dict(base.state_dict())
            opt.set_qat_scale(mode)
            if mode == "fp32":  # default fp32 installs no quantizer hook: flag-off path is the original code
                self.assertFalse(any(hasattr(m, "_qat_quantize") for m in opt.modules()))
            enable(opt, mode)
            for m_ in (base, opt):
                m_.enable_qat(True)
            ids = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(9))
            outs = []
            for m_ in (base, opt):
                m_.zero_grad()
                logits = m_(ids)
                logits = logits[0] if isinstance(logits, tuple) else logits
                logits.float().square().mean().backward()
                outs.append((logits.detach(), {n: p.grad.clone() for n, p in m_.named_parameters() if p.grad is not None}))
            self.assertLessEqual((outs[0][0] - outs[1][0]).abs().max().item(), TOL)
            self.assertEqual(outs[0][1].keys(), outs[1][1].keys())
            for n in outs[0][1]:
                self.assertLessEqual((outs[0][1][n] - outs[1][1][n]).abs().max().item(), TOL, n)


class QatFusedBitwiseMatrix(unittest.TestCase):
    """b-frdck review: dtype x scale-mode x shape matrix, forward and STE grad bit-identical to the reference."""

    def test_bitwise_matrix(self):
        g = torch.Generator().manual_seed(0)
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            for mode in ("fp32", "q15"):
                for shp in ((8, 32), (16, 100), (8, 64), (24, 672)):
                    with self.subTest(dtype=dt, mode=mode, shape=shp):
                        w = (torch.randn(*shp, generator=g) * 0.05).to(dt)
                        a, b = w.clone().requires_grad_(True), w.clone().requires_grad_(True)
                        yr, yf = ref(a, scale_mode=mode), fused(b, scale_mode=mode)
                        up = torch.randn(yr.shape, generator=g).to(yr.dtype)
                        (yr * up).sum().backward()
                        (yf * up).sum().backward()
                        self.assertEqual(yr.dtype, yf.dtype)
                        self.assertTrue(torch.equal(yr, yf))
                        self.assertEqual(a.grad.dtype, b.grad.dtype)
                        self.assertTrue(torch.equal(a.grad, b.grad))

    def test_nonfinite_nograd_retain_stacked(self):
        for mode in ("fp32", "q15"):
            for bad in (float("nan"), float("inf")):
                w = torch.randn(8, 64)
                w[0, 0] = bad
                self.assertTrue(torch.equal(ref(w, scale_mode=mode).isnan(), fused(w, scale_mode=mode).isnan()))
            w = torch.randn(8, 64)
            self.assertFalse(fused(w, scale_mode=mode).requires_grad)
            b = w.clone().requires_grad_(True)
            y = fused(b, scale_mode=mode)
            y.sum().backward(retain_graph=True)
            y.sum().backward()
            self.assertTrue(bool((b.grad == 2).all()))
            s = torch.randn(3, 128, 64)
            a2, b2 = s.clone().requires_grad_(True), s.clone().requires_grad_(True)
            r = _fq_stacked(a2, lambda x: ref(x, scale_mode=mode))
            f = _fq_stacked(b2, lambda x: fused(x, scale_mode=mode))
            up = torch.randn(r.shape)
            (r * up).sum().backward()
            (f * up).sum().backward()
            self.assertTrue(torch.equal(r, f) and torch.equal(a2.grad, b2.grad))


class QatFusedFlagWiring(unittest.TestCase):
    src = TRAIN.read_text()

    def test_flag_default_off_and_gated(self):
        self.assertRegex(self.src, r'"--qat-fused", action="store_true"')
        self.assertIn("if args.qat_fused:\n        from experiments.t64_quality import qat_fused", self.src)
        self.assertIn('("qat_fused", False)', self.src)  # default stays out of run meta
        self.assertIn("--qat-fused is mutually exclusive with --qat-fast", self.src)

    def test_no_import_side_effects(self):
        import experiments.t64_quality.qat_fused as q
        self.assertFalse(hasattr(q, "_ENABLED"))


def tiny_config():
    return T64CSConfig(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2,
                       head_dim=16, n_groups=1, n_physical_layers=1, loops=2,
                       shared_ffn_hidden=128, num_experts=2, expert_ffn_hidden=64,
                       core_resident=False, route_mode="per_layer", max_seq_len=32,
                       use_engram=False, engram_v2=dict(orders=[2, 3], heads=2,
                       d_head=16, rows=[17, 29], table_bits=8))


if __name__ == "__main__":
    unittest.main()
