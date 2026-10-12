"""Engram slot IDs must match the actual PyTorch ngram hasher."""
import unittest
import numpy as np
import torch
from experiments.t64_quality.audit_ultra_engram_hash_aliasing import slots_for,SLOTS
from experiments.t64_quality.t64cs_hybrid import ngram_slot_ids,_H2,_H3

class HashAliasTests(unittest.TestCase):
 def test_numpy_hash_matches_model_reference(self):
  rng=np.random.default_rng(1996)
  gram=rng.integers(1,8192,size=(100,3),dtype=np.int64)
  ids=torch.tensor(gram[:,2:],dtype=torch.long)
  left=torch.tensor(gram[:,:2],dtype=torch.long)
  # Take first modeled position to force input left-context into hashes.
  b,t=ngram_slot_ids(ids[:,:1],SLOTS,8192,left_ctx=left)
  np.testing.assert_array_equal(slots_for(gram[:,1:],_H2),b.flatten().numpy())
  np.testing.assert_array_equal(slots_for(gram,_H3),t.flatten().numpy())
 def test_invalid_keys_rejected(self):
  with self.assertRaises(ValueError):
   slots_for(np.zeros((1,4),dtype=np.int64),_H2)
 def test_known_collision_for_small_slots(self):
  keys=np.asarray([[1,5],[1,5],[3,8],[9,5],[3,8]],dtype=np.int64)
  vals=slots_for(keys,_H2,num_slots=3)
  self.assertEqual(int(vals[0]),int(vals[1]))
  self.assertEqual(int(vals[2]),int(vals[4]))

if __name__=="__main__":unittest.main()
