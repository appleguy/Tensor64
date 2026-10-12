"""Exact-key fallback, collision denial, cold-start and gradient tests."""
import unittest
import torch
from experiments.t64_quality.collision_aware_engram import ExactKeyEngram,hash_ids,pack_key,plan_one_table
from experiments.t64_quality.t64cs_hybrid import T64CSConfig

def collision(arity,slots):
    found={}
    for i in range(1,1000):
        gram=tuple([1]*(arity-1)+[i])
        k=int(hash_ids(torch.tensor([gram]),slots)[0])
        if k in found and found[k]!=gram:return found[k],gram
        found[k]=gram
    raise RuntimeError("cannot find synthetic hash collision")

class TestExactEngram(unittest.TestCase):
    def setUp(self):
        self.cfg=T64CSConfig(vocab_size=256,d_model=32,n_heads=1,n_kv_heads=1,
                            head_dim=32,engram_dim=8,engram_slots=17)
    def test_reference_hash_and_key(self):
        self.assertEqual(int(pack_key(torch.tensor([1,2,3]))),(1<<28)+(2<<14)+3)
        a,b=collision(2,17)
        self.assertEqual(int(hash_ids(torch.tensor([a]),17)[0]),
                         int(hash_ids(torch.tensor([b]),17)[0]))
    def test_collision_denied_exact_matching(self):
        a,b=collision(2,17)
        tri=(1,2,3)
        model=ExactKeyEngram(self.cfg,slots=17)
        info=model.admit([a,a,a,b],[tri])
        self.assertEqual(info[0].refused_alias_keys,1)
        self.assertEqual(info[0].installed_keys,1)
        self.assertEqual(info[0].distinct_keys,2)
        x=torch.zeros((2,1,self.cfg.d_model))
        ids=torch.tensor([[a[-1]],[b[-1]]])
        left=torch.tensor([[44,a[0]],[44,b[0]]])
        with torch.no_grad():
            y,stats=model(x,ids,left)
        self.assertTrue(torch.equal(y,x)) # exact zero cold-start
        self.assertAlmostEqual(float(stats["bigram_hit"]),0.5,places=6)
    def test_training_gain_learns_and_table_gradients_follow(self):
        model=ExactKeyEngram(self.cfg,slots=17)
        model.admit([(1,5)]*5,[(2,1,5)]*5)
        x=torch.randn((2,3,self.cfg.d_model))
        ids=torch.tensor([[5,5,5],[5,5,5]])
        left=torch.tensor([[2,1],[2,1]])
        optim=torch.optim.SGD(model.parameters(),lr=.08)
        zeroed,_=model(x,ids,left)
        self.assertTrue(torch.equal(zeroed,x))
        for _ in range(3):
            optim.zero_grad()
            y,metrics=model(x,ids,left)
            loss=(y**2).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(model.gain_raw.grad))
            optim.step()
        self.assertNotEqual(float(model.gain_raw.detach()),0)
        altered,_=model(x,ids,left)
        self.assertGreater(float((altered-x).abs().max()),0)
    def test_cannot_reassign_after_training(self):
        model=ExactKeyEngram(self.cfg,slots=17)
        model.admit([(1,2)],[(1,2,3)])
        with torch.no_grad(): model.gain_raw.fill_(.01)
        with self.assertRaises(RuntimeError):
            model.admit([(4,5)],[(4,5,6)])
if __name__=="__main__":unittest.main()
