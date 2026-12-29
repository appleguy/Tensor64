import unittest
from v8_four_rank import build, divergence, size, IMAGE_BYTES


class FourRank(unittest.TestCase):
    def test_storage(self):
        self.assertEqual(IMAGE_BYTES-size(False), 6336000)
        self.assertEqual(size(False)-size(True), 14598144)

    def test_reader_types(self):
        for down in (False, True):
            src = build(down)
            self.assertIn("tb_v8_decode_q4(buffer + 144 * i", src)
            self.assertIn("TABLE_TYPE = Q4_K", src)
            self.assertIn("SELECTED == 4", src)
            self.assertIn("BIND(v, \"attn_v\", Q8_0", src)
            self.assertEqual("return layer < 9 && layer % 3 ? Q4_K : Q6_K;" in src, not down)
            self.assertIn(f"#define TB_GGUF_BYTES {size(down)}u", src)

    def test_paired(self):
        orig = dict(a=[2,7], b=[3,8,1], c=[7])
        self.assertEqual(divergence(orig, dict(a=[4,7], b=[3,7], c=[7])),
                         dict(first=['a'], later=['b'], unchanged=['c']))
        with self.assertRaises(ValueError):
            divergence(orig, {})
