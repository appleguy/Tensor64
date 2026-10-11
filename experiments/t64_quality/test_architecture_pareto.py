import unittest
from experiments.t64_quality.architecture_pareto import candidates,evaluate
class TestPareto(unittest.TestCase):
 def test_kv_share_reduces_memory(self):
  c=candidates();a=evaluate(c['baseline_hybrid']);b=evaluate(c['kv_shared'])
  self.assertLess(b['kv_bytes_per_token'],a['kv_bytes_per_token'])
 def test_mqa_reduces_memory(self):
  c=candidates();a=evaluate(c['kv_shared']);b=evaluate(c['kv_shared_mqa'])
  self.assertLess(b['kv_bytes_per_token'],a['kv_bytes_per_token'])
 def test_smaller_vocab_reduces_head(self):
  c=candidates();a=evaluate(c['kv_shared_mqa']);b=evaluate(c['kv_shared_mqa_vocab4096'])
  self.assertLess(b['head_bytes_per_token'],a['head_bytes_per_token'])
 def test_top1_reduces_loads(self):
  c=candidates();a=evaluate(c['kv_shared_mqa']);b=evaluate(c['kv_shared_mqa_top1'])
  self.assertLess(b['expert_loads_per_token'],a['expert_loads_per_token'])
 def test_context_monotonic(self):
  c=candidates()['kv_shared_mqa'];a=evaluate(c,512);b=evaluate(c,4096)
  self.assertGreater(a['rdram_inventory_margin_bytes'],b['rdram_inventory_margin_bytes'])
 def test_four_k_context_exceeds_reserve(self):
  c=candidates()['kv_shared_mqa'];self.assertLess(evaluate(c,4096)['rdram_inventory_margin_bytes'],1024*1024)
if __name__=='__main__':unittest.main()
