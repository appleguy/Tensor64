"""CPU regression contracts for the post-audit optimization slate."""
import copy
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

    def test_sparse_adam_compile_rejected_before_patching(self):
        cfg = _tiny_a2_cfg()
        model = H.T64CSHybrid(cfg)
        with self.assertRaisesRegex(ValueError, "compile"):
            K.apply_optimizations(model, cfg, ["engram_sparse_adam"], compile_mode="model")

    def test_direct_compiled_embedding_has_functional_gradients(self):
        # AOT eager exercises functional backward capture without a GPU/compiler toolchain.
        idx = torch.tensor([1, 1, 4, 7])
        ref = torch.randn(11, 8, requires_grad=True)
        opt = ref.detach().clone().requires_grad_(True)
        F.embedding(idx, ref).square().sum().backward()
        fn = torch.compile(K.inplace_grad_embedding, backend="aot_eager", fullgraph=True)
        fn(idx, opt).square().sum().backward()
        torch.testing.assert_close(opt.grad, ref.grad, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
