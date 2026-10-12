"""Physical-primitive-vs-optimistic-model and provisional runtime reserve tests."""
import json
import unittest
from experiments.t64_quality.audit_ultra_n64_streaming_sensitivity import (
 evaluate,PHYSICAL,RESERVE,CONFIGS
)
class SensitivityTests(unittest.TestCase):
 def test_cost_sensitivity_and_rdram_reserve(self):
  p=json.loads(PHYSICAL.read_text())
  r=json.loads(RESERVE.read_text())
  x=evaluate(p,r)
  self.assertEqual(len(x["items"]),len(CONFIGS))
  self.assertGreater(x["total_provisional_runtime_reserve_bytes"],0)
  for row in x["items"]:
   self.assertGreater(row["projected_optimized_ROM_bandwidth_only_ceiling_tok_s"],
                      row["measured_primitive_ROM_bandwidth_only_ceiling_tok_s"])
   self.assertEqual(row["headroom_after_provisional_reserve_bytes"],
       row["rdram_model_only_headroom_bytes"]-x["total_provisional_runtime_reserve_bytes"])
   self.assertFalse(row["native_decoder_measured"])
 def test_physical_provenance_gate(self):
  p=json.loads(PHYSICAL.read_text());r=json.loads(RESERVE.read_text())
  p["classification"]="unverified"
  with self.assertRaises(ValueError):evaluate(p,r)
if __name__=="__main__":unittest.main()
