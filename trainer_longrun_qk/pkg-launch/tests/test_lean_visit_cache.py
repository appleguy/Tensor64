"""Exercise two recurrent passes, nonzero causal lags and surviving rows."""
import unittest
import torch
from experiments import recurrent_moe as ref
from experiments.lean_compact import VisitCache


class VisitCacheTest(unittest.TestCase):
    def test_grouped_decode_and_reordering(self):
        self.check_decode_and_reordering(12, 4)

    def test_equal_head_decode_and_reordering(self):
        self.check_decode_and_reordering(8, 8)

    @torch.inference_mode()
    def check_decode_and_reordering(self, q_heads, kv_heads):
        torch.manual_seed(1341)
        cfg = ref.Config.haidass(q_heads=q_heads, kv_heads=kv_heads, head_dim=8, width=32,
                                 vocab=41, experts=5, dense_width=32, expert_width=16)
        net = ref.RecurrentMoE(cfg).eval()
        for module in net.modules():
            if isinstance(module, ref.Attention):
                module.canon.uniform_(-.2, .2)
        for widths in ((2, 3, 3, 4), (2, 2, 4, 4), (3, 3, 3, 3), (4, 4, 2, 2)):
            for block, width in zip(net.core, widths):
                block.top = width
            rows = [[1, 5, 3], [3, 8, 7], [11, 8, 9]]
            original = ref.F
            cache = VisitCache(ref, net)
            for order in ([2, 0], [0], [0], []):
                with cache:
                    logits, ids = cache.forward(rows, "cpu")
                    self.assertEqual([t.shape[-1] for t in cache.routes], list(widths)*2)
                    self.assertEqual(len({k.data_ptr() for k, v in cache.kv}), 10)
                    self.assertTrue(all(k.shape[1] == v.shape[1] == kv_heads for k, v in cache.kv))
                    self.assertFalse(torch.equal(cache.kv[1][0], cache.kv[5][0]))
                    self.assertTrue(all(k.dtype == v.dtype == torch.float16 for k,v in cache.kv))
                full = net(torch.tensor(rows))[0][:, -1]
                torch.testing.assert_close(logits, full, atol=.002, rtol=.001)
                with VisitCache(ref, net) as fresh:
                    rebuilt, _ = fresh.forward(rows, "cpu")
                torch.testing.assert_close(logits, rebuilt, atol=.0002, rtol=.0002)
                rows = [rows[i]+[ids[i]] for i in order]
            self.assertIs(original, ref.F)
