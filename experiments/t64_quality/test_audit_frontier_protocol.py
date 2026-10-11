import unittest
from experiments.t64_quality.audit_frontier_protocol import audit
from experiments.t64_quality.prepare_frontier_jobs import build_jobs
class TestProtocol(unittest.TestCase):
 def test_matched(self):self.assertEqual(audit(build_jobs())['candidate_count'],6)
 def test_reject_mismatched_seed(self):
  j=build_jobs();j[0]['seed']=17
  with self.assertRaisesRegex(ValueError,'seed'):audit(j)
 def test_reject_unverified_sampler_change(self):
  j=build_jobs();j[0]['arch']['vocab_size']=4096
  with self.assertRaisesRegex(ValueError,'sampler'):audit(j)
if __name__=='__main__':unittest.main()
