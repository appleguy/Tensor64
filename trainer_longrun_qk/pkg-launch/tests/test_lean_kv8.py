"""Check the 8/8 compact attention boundary without a checkpoint or GPU."""
import unittest
from unittest.mock import Mock

import torch

from experiments.lean_compact import KV8Attention, pack_kv, unpack_kv


class TestKV8(unittest.TestCase):
    def test_rows_have_independent_scales(self):
        row = torch.linspace(-1, 1, 64)
        x = torch.stack([row, 500 * row, row * 0, row * 1e-8])
        q, scale = pack_kv(x)
        self.assertEqual((q.dtype, scale.dtype), (torch.int8, torch.float16))
        self.assertEqual(scale.shape, (4, 1))
        self.assertEqual(q.nbytes + scale.nbytes, 4 * 66)
        self.assertEqual(q[0].tolist(), pack_kv(x[:1])[0][0].tolist())
        self.assertEqual(q[0, 0].item(), -127)
        self.assertEqual(q[0, -1].item(), 127)
        self.assertTrue((q[2:] == 0).all())
        y = unpack_kv((q, scale), x.dtype)
        self.assertTrue(((x - y).abs() <= .51 * scale.float()).all())

    def test_mask_query_and_dtype(self):
        f = Mock()
        observer = KV8Attention(f)
        x = torch.linspace(-3, 3, 2048).reshape(2, 8, 2, 64).bfloat16()
        mask = torch.eye(2, dtype=torch.bool)
        observer.scaled_dot_product_attention(x, x, -x, attn_mask=mask)
        args, kwargs = f.scaled_dot_product_attention.call_args
        self.assertIs(args[0], x)
        self.assertIs(kwargs['attn_mask'], mask)
        self.assertEqual(args[1].dtype, x.dtype)
        self.assertFalse(torch.equal(args[1], x))
        self.assertTrue(torch.equal(args[1], -args[2]))
        self.assertEqual(observer.vectors, 64)
        with self.assertRaises(ValueError):
            observer.scaled_dot_product_attention(x, x[:, :4], x[:, :4])


if __name__ == "__main__":
    unittest.main()
