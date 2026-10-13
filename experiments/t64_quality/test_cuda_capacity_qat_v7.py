"""Admission assertions for sequential CUDA-only capacity, MoE and QAT studies."""
import os
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_cuda_capacity_qat_v7 import ARMS,ROOT,PRIOR,PHASES,validate
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,footprint_report

class CUDACapacityQATAdmission(unittest.TestCase):
 def test_configured_arms_fit_locked_N64_rom_and_hot_KV(self):
  validate()
  self.assertEqual(len(ARMS),9)
  self.assertEqual(len({n for n,_,_ in ARMS}),len(ARMS))
  for name,arch,qat in ARMS:
   x=footprint_report(T64CSConfig(**arch))
   self.assertLess(x["cart_sdram_bytes"],64_000_000)
   self.assertLessEqual(x["rdram"]["kv_bytes_ctx256"],262144)
   self.assertEqual(x["params"]["effective_layers"],12)
   self.assertGreaterEqual(qat,.5)
 def test_qat_schedule_only_changed_variable(self):
  names={a:(cfg,q) for a,cfg,q in ARMS}
  self.assertEqual(names["Q50_dense_control"][0],names["Q75_dense_control"][0])
  self.assertEqual(names["Q50_dense_control"][1],.5)
  self.assertEqual(names["Q75_dense_control"][1],.75)
 def test_fine_grained_experts_trade_traffic_for_capacity(self):
  names={a:footprint_report(T64CSConfig(**cfg)) for a,cfg,_ in ARMS}
  self.assertEqual(names["M16_top2_h256"]["pi_stream"]["bytes_per_token"],
                   names["M32_top2_h256"]["pi_stream"]["bytes_per_token"])
  self.assertGreater(names["M32_top2_h256"]["cart_sdram_bytes"],
                     names["M16_top2_h256"]["cart_sdram_bytes"])
  self.assertLess(names["M32_top2_h128"]["pi_stream"]["bytes_per_token"],
                  names["M16_top2_h256"]["pi_stream"]["bytes_per_token"])
  self.assertEqual(names["M32_top2_h256"]["pi_stream"]["expert_loads_per_token"],8)
  self.assertEqual(names["M8_top1_h512"]["pi_stream"]["expert_loads_per_token"],4)
 def test_GQA_KV1_halves_hot_memory(self):
  r={a:footprint_report(T64CSConfig(**cfg)) for a,cfg,_ in ARMS}
  self.assertEqual(r["GQA_KV1"]["rdram"]["kv_bytes_ctx256"],131072)
  self.assertEqual(r["Q75_dense_control"]["rdram"]["kv_bytes_ctx256"],262144)
 def test_no_auto_gpu_admission_without_prior_series(self):
  self.assertTrue(str(PRIOR).endswith("events.jsonl"))
  self.assertEqual(PHASES,(("canary",48,98304),("study",20000,163840000)))
  self.assertIn("cuda_large_capacity_moe_qat",str(ROOT))
if __name__=="__main__":
 unittest.main()
