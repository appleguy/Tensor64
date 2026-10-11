import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from experiments.t64_quality.eval_answer_likelihood import score_answer, verify_eval_lock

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
    def test_lock_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'sample.jsonl';p.write_text('{"id":"one"}\n')
            lock=p.with_suffix('.lock.json')
            lock.write_text(json.dumps({'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':1}))
            verify_eval_lock(p)
            p.write_text('{"id":"two"}\n')
            with self.assertRaises(ValueError):verify_eval_lock(p)
if __name__=='__main__':unittest.main()
