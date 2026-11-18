import math
import unittest

from experiments.g2b_sft_design.retro_run.d640.tok4k8k.flat_projection_audit import byte_vocab, confirmed_rows, starts


class FlatProjectionTest(unittest.TestCase):
    def test_split_unicode_uses_distinct_byte_boundaries(self):
        self.assertEqual(starts([7, 8, 9], {7: b"\xc3", 8: b"\xa9", 9: b"!"}, b"\xc3\xa9!"),
                         [0, 1, 2])
        with self.assertRaises(ValueError):
            starts([7], {7: b"\xc3"}, b"\xc3\xa9")

    def test_byte_vocab_does_not_guess_controls_from_delimiters(self):
        cfg = {"model": {"type": "BPE", "vocab": {"<ordinary>": 1, "<control>": 2}},
               "decoder": {"type": "ByteLevel"}, "added_tokens": [{"id": 2, "special": True}]}
        self.assertEqual(byte_vocab(cfg), {1: b"<ordinary>"})

    def test_next_ids_and_unnormalized_mass(self):
        record = {"n": 2, "ids": [7, 8], "top_ids": [list(range(32)), list(range(32))],
                  "top_lp": [[math.log(.02)] * 32] * 2}
        self.assertAlmostEqual(list(confirmed_rows(record, [7, 8]))[1][2], .64)
        for ids in ([8, 7], [0, 7, 8], [7]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                list(confirmed_rows(record, ids))
        record["top_lp"] = record["top_lp"][:1]
        with self.assertRaises(ValueError):
            list(confirmed_rows(record, [7, 8]))
