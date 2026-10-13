"""Static old-Q1 vs new-G3 physical-performance admission, no hardware access."""
import json
from pathlib import Path
import unittest
from experiments.t64_quality.audit_grouped_full_decoder_integration_gate_v1 import audit

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"docs/research_notes/2026-10-13_grouped_256KV_actual_decoder_admission_v1.json"
class NativeGroupedDecoderAdmissionTest(unittest.TestCase):
 def test_proofs_explicitly_exclude_native_tps_claims(self):
  a=json.loads(REPORT.read_text())
  b=audit()
  self.assertEqual(a,b)
  self.assertTrue(all(b["all_source_facts_verified"].values()))
  self.assertFalse(b["native_full_grouped_decoder_toks_per_sec_measured"])
  self.assertFalse(b["native_full_grouped_decoder_complete_rdram_highwater_measured"])
  self.assertFalse(b["physical_console_accessed"])
  self.assertFalse(b["training_performed"])
 def test_legacy_and_grouped_are_not_interchangeable(self):
  r=audit()
  self.assertIn("80-token context",r["legacy_generative_decoder"])
  self.assertIn("synthetic groups",r["grouped_stream_probe"])
  self.assertGreaterEqual(len(r["missing_requirements"]),5)
  self.assertIn("NOT_ADMITTED",r["status"])
 def test_small_synthetic_heap_margin_does_not_promote_full_decoder(self):
  r=audit()
  self.assertEqual(r["measured_synthetic_heap_min_remaining_bytes"],326088)
  self.assertLess(r["measured_synthetic_heap_min_remaining_bytes"],512*1024)
  self.assertFalse(r["native_full_grouped_decoder_complete_rdram_highwater_measured"])
if __name__=="__main__":unittest.main()
