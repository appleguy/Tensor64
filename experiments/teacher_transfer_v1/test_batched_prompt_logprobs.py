import unittest
from types import SimpleNamespace as N
from batched_prompt_logprobs import extract_rows

class T(unittest.TestCase):
    def test_extract_rows(self):
        lp = [None, {5: N(rank=2, logprob=-1.234567), 9: N(rank=1, logprob=-0.5), 7: N(rank=40, logprob=-9.0)}]
        rows = extract_rows([3, 5], lp, 32)
        self.assertIsNone(rows[0])
        self.assertEqual(rows[1]['tgt'], -1.234567)
        self.assertEqual(rows[1]['top'], [[9, -0.5], [5, -1.23457]])  # ranked, rank 40 dropped, rounded to 5 places

    def test_target_outside_dict(self):
        self.assertIsNone(extract_rows([4], [{1: N(rank=1, logprob=-0.1)}], 32)[0]['tgt'])

if __name__ == '__main__':
    unittest.main()
