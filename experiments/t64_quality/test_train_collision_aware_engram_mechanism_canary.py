"""Confirm synthetic causal test truly forces aliasing in BOTH model tables."""
import unittest
import torch
from experiments.t64_quality.train_collision_aware_engram_mechanism_canary import (
    find_double_collision,ClassifyEngram
)
from experiments.t64_quality.collision_aware_engram import hash_ids
from experiments.t64_quality.t64cs_hybrid import T64CSConfig

class MechanisticCanaryTests(unittest.TestCase):
 def setUp(self):
    self.cfg=T64CSConfig(vocab_size=256,d_model=32,n_heads=1,n_kv_heads=1,
                         head_dim=32,engram_dim=8,engram_slots=17)
 def test_both_hash_tables_collide(self):
    first,second=find_double_collision(17,256)
    self.assertNotEqual(first,second)
    self.assertEqual(first[:2],second[:2])
    self.assertEqual(int(hash_ids(torch.tensor([first[1:]]),17)[0]),
                     int(hash_ids(torch.tensor([second[1:]]),17)[0]))
    self.assertEqual(int(hash_ids(torch.tensor([first]),17)[0]),
                     int(hash_ids(torch.tensor([second]),17)[0]))
 def test_current_hashed_module_is_indistinguishable_but_guard_denies(self):
    first,second=find_double_collision(17,256)
    pair=(first,second)
    tok=torch.tensor([[first[-1]],[second[-1]]])
    ctx=torch.tensor([first[:2],second[:2]])
    x=torch.zeros((2,1,self.cfg.d_model))
    h=ClassifyEngram(self.cfg,'hashed',pair)
    e=ClassifyEngram(self.cfg,'exact',pair)
    with torch.no_grad():
        h1,_=h.memory(x,tok,ctx)
        e1,stat=e.memory(x,tok,ctx)
    self.assertTrue(torch.equal(h1[0],h1[1]))
    self.assertTrue(torch.equal(e1,x))
    self.assertAlmostEqual(float(stat['bigram_hit']),0.5)
    self.assertAlmostEqual(float(stat['trigram_hit']),0.5)
    self.assertEqual(e.admission[0].refused_alias_keys,1)
    self.assertEqual(e.admission[1].refused_alias_keys,1)
if __name__=='__main__':
 unittest.main()
