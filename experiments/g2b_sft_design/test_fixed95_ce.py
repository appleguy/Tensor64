import math
import unittest
import torch
from experiments.g2b_sft_design import fixed95_ce as C

class Tok:  # one id per character, ids >= 9
    encode_special_tokens = False
    def encode(self, t, add_special_tokens=False):
        class R: ids = [9 + ord(c) % 50 for c in t]
        return R

class T(unittest.TestCase):
    def test_uniform_model_gives_log_v(self):
        V = 64
        fn = lambda ids: torch.zeros(C.SEQ, V)
        rows = [{'id': 'a', 'question': 'q', 'neutral_reference': 'abc', 'ultra_reference': 'abcd'}]
        orig = C.text_ids; C.text_ids = lambda tok, t: [9 + ord(c) % 50 for c in t]
        try:
            res = C.score(fn, Tok(), rows, lambda tok, turns: [0, 5, 10, 6])
        finally:
            C.text_ids = orig
        s = C.summarize(res)
        self.assertAlmostEqual(s['neutral_reference']['nats_per_token'], math.log(V), places=4)
        self.assertAlmostEqual(s['ultra_reference']['bits_per_byte'], math.log(V) / math.log(2) * 4 / 4, places=4)
        self.assertEqual(res[0]['neutral_reference']['tokens'], 3)
        self.assertAlmostEqual(s['neutral_reference']['eos_nats_mean'], math.log(V), places=4)

    def test_truncation_keeps_eos(self):
        ids, first, n = C.build_ids([0] * 10, [9] * C.SEQ)
        self.assertEqual(len(ids), C.SEQ); self.assertEqual(ids[-1], C.EOS); self.assertEqual(n, C.SEQ - 11)

if __name__ == '__main__':
    unittest.main()
