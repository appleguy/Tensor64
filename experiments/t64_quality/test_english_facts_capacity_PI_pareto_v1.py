"""CPU-only invariants for honest N64 capacity frontier and selected models."""
import json
from pathlib import Path
import unittest
from experiments.t64_quality.audit_english_facts_capacity_PI_pareto_v1 import (
    BASE,CANDIDATES,
)

REPORT=Path(__file__).resolve().parents[2]/"docs/research_notes/2026-10-13_english_facts_capacity_PI_pareto_v1.json"

class ArchitectureFrontierTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.j=json.loads(REPORT.read_text())
  cls.a={row["name"]:row for row in cls.j["candidates"]}

 def test_complete_model_candidate_set_and_original_tokenizer(self):
  self.assertEqual(set(CANDIDATES),set(self.a))
  self.assertEqual(BASE["vocab_size"],8192)
  self.assertEqual(self.j["resident_hot_KV_ctx"],256)
  self.assertFalse(self.j["hardware_real_decoder_benchmarked"])
  self.assertFalse(self.j["training_performed"])

 def test_moe32_scales_parameters_without_scaling_expert_fetch(self):
  a,b=self.a["M16_Top2_E256"],self.a["M32_Top2_E256"]
  self.assertGreater(b["trained_parameter_count"],a["trained_parameter_count"])
  self.assertGreater(b["trained_parameter_count"],50_000_000)
  self.assertEqual(a["modeled_PI_bytes_per_token"],b["modeled_PI_bytes_per_token"])
  self.assertEqual(a["expert_loads_per_generated_token"],b["expert_loads_per_generated_token"])
  self.assertTrue(b["ROM_flat64MB_capacity_screen"])

 def test_smaller_experts_reduce_idealized_bytes_without_claiming_latency(self):
  a=self.a["M32_Top2_E256"];b=self.a["M32_Top2_E128"]
  self.assertLess(b["modeled_PI_bytes_per_token"],a["modeled_PI_bytes_per_token"])
  self.assertTrue(b["partial_RDRAM_8MiB_capacity_screen"])

 def test_asymmetric_18_step_keeps_PI_and_hot_KV_fixed(self):
  a=self.a["G8_2groups_2layers_3passes"]
  b=self.a["AS18_4plus5_FFN1792"]
  self.assertEqual(a["modeled_PI_bytes_per_token"],b["modeled_PI_bytes_per_token"])
  self.assertEqual(a["hot_kv_ctx256_bytes"],b["hot_kv_ctx256_bytes"])
  self.assertEqual(a["effective_steps"],12)
  self.assertEqual(b["effective_steps"],18)
  self.assertLess(b["modeled_current_kernel_tok_per_sec"],a["modeled_current_kernel_tok_per_sec"])

 def test_wide_dense_cases_not_claimed_physical_deployable(self):
  wide=self.a["D768_FFN2304"]
  self.assertFalse(wide["partial_RDRAM_8MiB_capacity_screen"])
  self.assertLess(wide["ideal_PI_only_tok_per_sec_at_measured_11980890Bps"],1.0)
  self.assertFalse(wide["ROM_flat64MB_capacity_screen"] and wide["partial_RDRAM_8MiB_capacity_screen"])

 def test_PI_ceiling_never_declared_full_decoder_speed(self):
  self.assertTrue(self.j["PI_rate_14MBps_claim_unverified"])
  for x in self.j["candidates"]:
   self.assertTrue(x["trained_parameter_count"]>0)
   self.assertEqual(x["hot_kv_ctx256_bytes"]%1024,0)
   self.assertIn("No inference kernels",x["caution"])

if __name__=="__main__":unittest.main()
