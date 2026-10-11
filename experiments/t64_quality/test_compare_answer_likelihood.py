import unittest
from experiments.t64_quality.compare_answer_likelihood import compare

class TestCompare(unittest.TestCase):
    def setUp(self):
        self.a={'eval_sha256':'dataset','checkpoint_sha256':'a','rows':[{'id':'1','answer_tokens':2,'answer_nll':3.0},{'id':'2','answer_tokens':4,'answer_nll':4.0}]}
        self.b={'eval_sha256':'dataset','checkpoint_sha256':'b','rows':[{'id':'2','answer_tokens':4,'answer_nll':3.0},{'id':'1','answer_tokens':2,'answer_nll':2.0}]}
    def test_paired_weighted(self):
        x=compare(self.a,self.b)
        self.assertAlmostEqual(x['b_minus_a_token_weighted_nll'],-1.0)
        self.assertEqual(x['b_lower_nll_rows'],2)
    def test_dataset_mismatch(self):
        self.b['eval_sha256']='different'
        with self.assertRaises(ValueError):compare(self.a,self.b)
    def test_tokenizer_mismatch(self):
        self.b['rows'][0]['answer_tokens']=5
        with self.assertRaises(ValueError):compare(self.a,self.b)
    def test_row_mismatch(self):
        self.b['rows'][0]['id']='different'
        with self.assertRaises(ValueError):compare(self.a,self.b)
if __name__=='__main__':unittest.main()
