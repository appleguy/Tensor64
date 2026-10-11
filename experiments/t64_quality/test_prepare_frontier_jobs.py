import unittest
from experiments.t64_quality.prepare_frontier_jobs import build_jobs
class TestFrontierJobs(unittest.TestCase):
 def test_matched_tokens(self):
  jobs=build_jobs()
  self.assertEqual(len(jobs),6)
  self.assertEqual({j['tokens'] for j in jobs},{81920000})
  self.assertEqual({j['seed'] for j in jobs},{1996})
 def test_variants_distinct(self):
  jobs=build_jobs()
  self.assertEqual(len({str(j['arch']) for j in jobs}),len(jobs))
 def test_no_execution(self):
  self.assertTrue(all(j['status']=='PREPARED_NOT_LAUNCHED' for j in build_jobs()))
if __name__=='__main__':unittest.main()
