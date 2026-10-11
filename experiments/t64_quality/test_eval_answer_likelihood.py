import unittest
from experiments.t64_quality.eval_answer_likelihood import score_answer

class TestLikelihood(unittest.TestCase):
    def test_uniform_logits(self):
        import torch
        class Tok:
            def __call__(self,text,add_special_tokens=False):return {'input_ids':[ord(c)%16 for c in text]}
        class Model:
            def __call__(self,x):return torch.zeros((1,x.shape[1],16))
        r=score_answer(Model(),Tok(),'P','AB',torch.device('cpu'))
        self.assertEqual(r['answer_tokens'],2)
        self.assertAlmostEqual(r['answer_nll'],2.7725887,places=5)
    def test_empty_target_rejected(self):
        import torch
        class Tok:
            def __call__(self,text,add_special_tokens=False):return {'input_ids':[ord(c)%16 for c in text]}
        with self.assertRaises(ValueError):score_answer(None,Tok(),'P','',torch.device('cpu'))
if __name__=='__main__':unittest.main()
