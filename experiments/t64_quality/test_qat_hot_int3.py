"""CPU unit tests for --qat-hot-int3 (47 census-selected tensors at 3-bit, rest INT4)."""
import subprocess
import sys
import unittest

import torch

from experiments.t64_quality.model import fake_quantize_tile_int4
from experiments.t64_quality.qat_scales import hot_census_names, qat_quantizer, set_qat_tensor_bits
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


class TestQatHotInt3(unittest.TestCase):
    def test_hot_census_names_count(self):
        names = hot_census_names()
        self.assertEqual(len(names), 47)
        self.assertEqual(len(set(names)), 47)

    def test_int4_unchanged_and_hot_int3_selective(self):
        cfg = T64CSConfig(
            d_model=64,
            n_physical_layers=2,
            n_groups=5,
            loops=2,
            core_resident=False,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            shared_ffn_hidden=64,
            vocab_size=256,
            max_seq_len=32,
            num_experts=4,
            top_k=1,
            expert_ffn_hidden=64,
            use_engram=False,
        )
        torch.manual_seed(0)
        m_int4 = T64CSHybrid(cfg)
        m_hot3 = T64CSHybrid(cfg)
        m_hot3.load_state_dict(m_int4.state_dict())
        m_int4.qat_enabled = True
        m_hot3.qat_enabled = True
        m_int4.set_qat_scale("q15")
        m_hot3.set_qat_scale("q15")

        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            y_int4, _ = m_int4(x)
            y_int4_copy, _ = m_hot3(x)
        self.assertTrue(torch.equal(y_int4, y_int4_copy))

        names = set(hot_census_names())
        set_qat_tensor_bits(m_hot3, names, bits=3, scale_mode="q15")

        matched = 0
        for name, mod in m_hot3.named_modules():
            if hasattr(mod, "weight") and f"{name}.weight" in names:
                self.assertIsNot(qat_quantizer(mod, m_hot3._qat_quantize), m_hot3._qat_quantize)
                matched += 1
        self.assertEqual(matched, 47)

        w = torch.randn(8, 32)
        q4 = fake_quantize_tile_int4(w, bits=4, scale_mode="q15")
        q3 = fake_quantize_tile_int4(w, bits=3, scale_mode="q15")
        self.assertFalse(torch.equal(q4, q3))
        self.assertLessEqual(len(torch.unique(q3[:8, :32])), 8)

        with torch.no_grad():
            y_hot3, _ = m_hot3(x)
        self.assertFalse(torch.equal(y_int4, y_hot3))

    def test_cli_mutual_exclusion_guards(self):
        for bad_flag in ("--qat-bits=3", "--qat-fast", "--qat-fused"):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; sys.argv = ['t', '--qat-hot-int3', sys.argv[1]]; "
                    "import experiments.t64_quality.train_t64cs_d640 as tr; tr.main()",
                    bad_flag,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, f"expected failure for {bad_flag}")

    def test_score_int3_qat_selective_linear(self):
        from codesign.numerics_v1 import cuda_qat
        import experiments.t64_quality.score_int3_qat as score_int3_qat

        torch.manual_seed(0)
        x = torch.randn(2, 64)
        w = torch.randn(16, 64)
        y3 = score_int3_qat.int3_qat_linear_batched_fp64_ste(x, w)
        y4 = cuda_qat.linear_batched_fp64_ste(x, w)
        self.assertEqual(y3.shape, (2, 16))
        self.assertFalse(torch.equal(y3, y4))

        cfg = T64CSConfig(
            d_model=64,
            n_physical_layers=2,
            n_groups=5,
            loops=2,
            core_resident=False,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            shared_ffn_hidden=64,
            vocab_size=256,
            max_seq_len=32,
            num_experts=4,
            top_k=1,
            expert_ffn_hidden=64,
            use_engram=False,
        )
        model = T64CSHybrid(cfg)
        hot_names = set(hot_census_names())
        hot_name = next(iter(hot_names)).removesuffix(".weight")
        hot_w = model.get_submodule(hot_name).weight
        non_hot_w = next(
            mod.weight
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear) and f"{name}.weight" not in hot_names
        )
        fallback_calls = []

        def fake_fallback(inp, weight):
            fallback_calls.append(weight.data_ptr())
            return torch.zeros(inp.shape[0], weight.shape[0])

        class _DummyCtx:
            def __init__(self, _model, *_args, _linear=None, **_kwargs):
                self._linear = _linear

            def __enter__(self):
                return self._linear

            def __exit__(self, *_exc):
                return False

        orig = score_int3_qat.ORIGINAL_SHARED_C_QAT
        score_int3_qat.ORIGINAL_SHARED_C_QAT = _DummyCtx
        try:
            with score_int3_qat.int3_qat_shared_c_qat(model, _linear=fake_fallback) as sel:
                _ = sel(x, hot_w)
                _ = sel(x, non_hot_w)
        finally:
            score_int3_qat.ORIGINAL_SHARED_C_QAT = orig

        self.assertEqual(fallback_calls, [non_hot_w.data_ptr()])


if __name__ == "__main__":
    unittest.main()
