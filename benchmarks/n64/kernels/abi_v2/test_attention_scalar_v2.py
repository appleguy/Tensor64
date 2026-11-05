import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import unittest
import torch
import torch.nn.functional as F
from benchmarks.n64.kernels.abi_v2.attention_scalar_v2 import attention


class ScalarAttentionTest(unittest.TestCase):
    def test_gqa_positions_and_chunks(self):
        gen = torch.Generator().manual_seed(340)
        q = torch.randn((4, 7, 8), generator=gen)
        k = torch.randn((2, 7, 8), generator=gen)
        v = torch.randn((2, 7, 8), generator=gen)
        positions = [0, 2, 4, 7, 8, 12, 15]
        for start, end in ((0, 7), (0, 2), (2, 5), (5, 7), (6, 7)):
            qp, kp = positions[start:end], positions[:end]
            mask = torch.tensor([[x <= y for x in kp] for y in qp])
            expected = F.scaled_dot_product_attention(q[:, start:end], k[:, :end].repeat_interleave(2, 0),
                                                      v[:, :end].repeat_interleave(2, 0), attn_mask=mask)
            actual = torch.tensor(attention(q[:, start:end].tolist(), k[:, :end].tolist(),
                                            v[:, :end].tolist(), qp, kp))
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_invalid(self):
        q = [[[1.0]]]
        with self.assertRaises(ValueError):
            attention(q, q, q, [0], [1])
        with self.assertRaises(ValueError):
            attention(q, q, [[[float('nan')]]], [0], [0])
        with self.assertRaises(ValueError):
            attention(q, q, q, [0], [0, 0])


if __name__ == '__main__':
    unittest.main()
