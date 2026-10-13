"""Test selective INT4 counterfactual without modifying pinned production model."""
import json
from pathlib import Path
import unittest
import torch
from experiments.t64_quality.audit_qat_head_causal_v1 import mode_quantizer
from experiments.t64_quality.model import fake_quantize_tile_int4
import experiments.t64_quality.t64cs_hybrid as H

R=Path(__file__).resolve().parents[2]
REPORT=R/"docs/research_notes/2026-10-13_G11_head_INT4_causal_ablation_v1.json"
class QATHeadCausalTests(unittest.TestCase):
 def test_selective_head_is_identity_only_for_head_matrix(self):
  head=torch.randn((8192,512))
  core=torch.randn((512,512))
  a=mode_quantizer("head_FP_core_INT4",fake_quantize_tile_int4)
  b=mode_quantizer("head_INT4_core_FP",fake_quantize_tile_int4)
  self.assertTrue(torch.equal(a(head),head))
  self.assertFalse(torch.equal(a(core),core))
  self.assertFalse(torch.equal(b(head),head))
  self.assertTrue(torch.equal(b(core),core))
 def test_global_quantizer_function_still_original(self):
  # Read-only probe restores production Python symbol after every run.
  self.assertIs(H.fake_quantize_tile_int4,fake_quantize_tile_int4)
 def test_observed_delta_recorded_without_claiming_additivity(self):
  j=json.loads(REPORT.read_text())
  self.assertTrue(j["CPU_readonly"])
  self.assertFalse(j["training_performed"])
  self.assertTrue(j["head_includes_tied_input_embedding_and_output_projection"])
  self.assertEqual(j["assistant_target_tokens"],3919)
  for record in j["results"].values():
   scores=record["scores"]
   self.assertGreater(scores["full_INT4_minus_FP"],0)
   self.assertGreater(scores["core_INT4_alone_minus_FP"],0)
   self.assertGreater(scores["tied_head_INT4_alone_minus_FP"],0)
  s=j["results"]["historical_G11"]["scores"]
  self.assertGreater(s["core_INT4_alone_minus_FP"],s["tied_head_INT4_alone_minus_FP"])
if __name__=="__main__":unittest.main()
