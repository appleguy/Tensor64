"""CPU logic checks. Run TRITON_INTERPRET=1 python tools/trainspeed/test_ragged_layout.py.

For GPU comparisons use ragged_bench with the same tuned config on both sides.
"""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch


def _load():
    source = Path(__file__).resolve().parents[2] / "trainer_longrun_qk/work/trainer_core/l1/ragged.py"
    spec = importlib.util.spec_from_file_location("ragged", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.environ.get("TRITON_INTERPRET") == "1", "requires the CPU Triton interpreter")
class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.r = _load()
        self.r._W_CACHE = True
        self.r._LAYOUT = "compact"
        self.r.HG_SPLIT = self.r.TUNED_CFG[8, 6][1]
        self.addCleanup(self.r._w_cache.clear)
        self.addCleanup(self.r._wt_cache.clear)

    def test_cache_and_fallback(self):
        r = self.r
        p = torch.nn.Parameter(torch.ones(4))
        first = r._bfw(p)
        self.assertIs(first, r._bfw(p))
        with torch.no_grad():
            p.add_(1)
        second = r._bfw(p)
        self.assertIsNot(first, second)
        self.assertTrue(torch.equal(second, p.bfloat16()))
        version = p._version
        p.data = torch.full_like(p, 3)
        self.assertEqual(version, p._version)
        self.assertTrue(torch.equal(r._bfw(p), p.bfloat16()))
        view = p.detach()
        self.assertIsNot(r._bfw(view), r._bfw(view))
        weights = tuple(torch.empty(*shape, device="meta") for shape in
                        ((64, 256, 512), (64, 128, 512), (64, 512, 256)))
        shared = torch.empty(1, 128)
        for layout in ("compact", "transpose"):
            r._LAYOUT = layout
            masters = tuple(torch.nn.Parameter(w) for w in weights)
            self.assertEqual(r._layout((8, 9), masters, 8, shared, None), layout)
            self.assertEqual(r._layout((8, 9), masters, 8, shared, weights), "0")
            self.assertEqual(r._layout((8, 9), masters, 8, None, None), "0")
            self.assertEqual(r._layout((8, 9), masters, 4, shared, None), "0")
            self.assertEqual(r._layout((9, 0), masters, 8, shared, None), "0")
        r._W_CACHE = False
        self.assertEqual(r._layout((8, 6), masters, 8, shared, None), "0")

    def test_transpose_refresh(self):
        r = self.r
        p = torch.nn.Parameter(torch.arange(2 * 64 * 512, dtype=torch.float32).view(2, 64, 512))
        first = r._bfw_transposed(p)
        self.assertTrue(first.is_contiguous())
        self.assertTrue(torch.equal(first, p.transpose(1, 2).bfloat16()))
        self.assertIs(first, r._bfw_transposed(p))
        with torch.no_grad():
            p.neg_()
        second = r._bfw_transposed(p)
        self.assertIsNot(first, second)
        self.assertTrue(torch.equal(second, p.transpose(1, 2).bfloat16()))
        version = p._version
        p.data = torch.ones_like(p)
        self.assertEqual(version, p._version)
        self.assertTrue(torch.equal(r._bfw_transposed(p), p.transpose(1, 2).bfloat16()))

    def _compare(self, cap, e, h, k, skew):
        r = self.r
        r._cap = cap
        r.PAIR_CFG, r.HG_SPLIT, r.OUT_CFG, r.WG_CFG = r.TUNED_CFG[cap]
        # CPU Triton stores BF16 as uint16. Its dot multiplies the raw bit
        # patterns and its casts truncate. Emulate just those two primitives
        # with PyTorch for both arms. All indexing and kernels run as written.
        from triton.runtime import interpreter as interp

        def dot(builder, a, b, acc, *args, **kwargs):
            def decode(x):
                return torch.from_numpy(x.data).view(torch.bfloat16).float()
            result = decode(a) @ decode(b) + torch.from_numpy(acc.data)
            return interp.TensorHandle(result.numpy(), acc.dtype.scalar)

        convert = interp._convert_float

        def cast(data, src, dst, rounding):
            if src == r.tl.float32 and dst == r.tl.bfloat16:
                return torch.from_numpy(data).bfloat16().view(torch.uint16).numpy()
            return convert(data, src, dst, rounding)

        self.enterContext(patch.object(interp.InterpreterBuilder, "create_dot", dot))
        self.enterContext(patch.object(interp, "_convert_float", cast))
        gen = torch.Generator().manual_seed(31)
        n, p = (65 if skew else e // k), h // 2
        expert = torch.arange(n * k).view(n, k) % (k if skew else e)
        expert = expert[:, torch.randperm(k, generator=gen)]
        params = tuple(torch.nn.Parameter(torch.randn(shape, generator=gen) * 0.04)
                       for shape in ((e, h, 512), (e, p, 512), (e, 512, h)))
        inputs = tuple(torch.randn(n, w, generator=gen, requires_grad=True) for w in (512, 512, p, k))
        dy = torch.randn(n, 512, generator=gen) * 0.001

        def step(mode):
            r._LAYOUT = mode
            for v in (*inputs, *params):
                v.grad = None
            y, counts = r.ragged_experts(*inputs[:3], expert, *params, inputs[3])
            self.assertEqual(y.grad_fn.compact, mode == "compact")
            self.assertEqual(y.grad_fn.transpose_weights, mode == "transpose")
            self.assertTrue(torch.equal(counts, torch.bincount(expert.flatten(), minlength=e)))
            y.backward(dy)
            return (y.detach(), *(v.grad for v in (*inputs, *params)))

        opt = torch.optim.SGD(params, lr=0.25)
        initial = tuple(w.detach().clone() for w in params)
        ref = step("0")
        opt.step()
        updated = tuple(w.detach().clone() for w in params)
        for mode in ("transpose", "compact"):
            with torch.no_grad():
                for w, old in zip(params, initial):
                    w.copy_(old)
            got = step(mode)
            for name, a, b in zip(("out", "a", "b", "shared", "mix", "gate", "up", "down"), ref, got):
                with self.subTest(layout=mode, tensor=name):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
            opt.step()
            for w, target in zip(params, updated):
                torch.testing.assert_close(w, target, atol=0, rtol=0)
                self.assertTrue(torch.equal(r._bfw(w), target.bfloat16()))

    def test_wide_skew_and_partial_tile(self):
        self._compare((8, 9), 64, 256, 8, True)

    def test_current_balanced(self):
        self._compare((8, 6), 128, 128, 16, False)


if __name__ == "__main__":
    unittest.main()
