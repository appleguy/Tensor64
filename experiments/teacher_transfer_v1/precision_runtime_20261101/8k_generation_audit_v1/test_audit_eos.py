"""Tiny CPU-only synthetic guards for native-training EOS prevalence counts."""
import unittest
import numpy as np
from audit_eos import inspect

class Original16KEOSReplayTests(unittest.TestCase):
 def test_exact_eos_counts_and_update_distribution(self):
  x=np.full((32,32,256),2,dtype=np.uint16)
  y=np.full_like(x,2)
  x[0,0,0]=0
  y[0,0,0]=0
  y[16,0,0]=0
  y[16,1,1]=0
  r=inspect(x,y,j4_updates=2)
  self.assertEqual(r["full_replay_targets"],32*32*256)
  self.assertEqual(r["full_replay_eos0_targets"],3)
  self.assertEqual(r["full_replay_pad1_targets"],0)
  self.assertEqual(r["full_replay_x_eos0"],1)
  self.assertEqual(r["candidate_J4_microbatches"],32)
  self.assertEqual(r["candidate_J4_eos0_targets"],3)
  self.assertEqual(r["candidate_J4_updates_with_zero_eos"],0)
  self.assertEqual(r["candidate_J4_min_eos_per_update"],1)
  self.assertEqual(r["candidate_J4_max_eos_per_update"],2)
 def test_missing_coverage_and_bad_dtype_fail(self):
  x=np.full((32,32,256),2,dtype=np.uint16)
  y=np.copy(x)
  with self.assertRaises(ValueError):inspect(x,y,j4_updates=3)
  with self.assertRaises(ValueError):inspect(x,y.astype(np.float32),j4_updates=2)
  with self.assertRaises(ValueError):inspect(x,y[:31],j4_updates=2)
 def test_no_eos_distinct_from_zero_training(self):
  y=np.full((16,32,256),2,dtype=np.uint16)
  r=inspect(np.copy(y),y,j4_updates=1)
  self.assertEqual(r["full_replay_eos0_targets"],0)
  self.assertEqual(r["candidate_J4_updates_with_zero_eos"],1)
if __name__=="__main__":unittest.main()
