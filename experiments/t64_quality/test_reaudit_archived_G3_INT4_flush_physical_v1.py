"""Offline regression of SHA-verified historic N64 INT4/PI overlap evidence."""
import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[2]
NEW=ROOT/"docs/research_notes/2026-10-13_physical_G3_INT4_ROM_SRAM_flush_reaudit_v1.json"
class PhysicalINT4ReauditTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.report=json.loads(NEW.read_text())
  cls.rows={r["name"]:r for r in cls.report["records"]}
 def test_every_original_rom_sram_reverified_and_scope_bounded(self):
  a=self.report
  self.assertTrue(a["all_three_raw_rom_and_sram_sources_sha_verified"])
  self.assertTrue(a["all_three_guest_status_DONE_CRC_and_build_id_verified"])
  self.assertFalse(a["original_console_hardware_accessed_by_this_audit"])
  self.assertFalse(a["actual_complete_decoder_generated_tokens_per_second_verified"])
  self.assertFalse(a["actual_complete_decoder_heap_highwater_verified"])
  self.assertFalse(a["PI_rate_14MBps_verified"])
  self.assertEqual(set(self.rows),{"no_flush","explicit_rspq_flush","sampled_heap_256KV"})
 def test_flush_changes_real_INT4_PI_overlap_at_same_physical_rate(self):
  old=self.rows["no_flush"];new=self.rows["explicit_rspq_flush"]
  self.assertFalse(old["rspq_explicit_flush"])
  self.assertTrue(new["rspq_explicit_flush"])
  self.assertGreater(old["median_concurrent_to_serial_ratio"],.998)
  self.assertLess(new["median_concurrent_to_serial_ratio"],.92)
  self.assertGreater(new["median_overlapped_rsp_work_fraction"],.9)
  self.assertLess(abs(old["physical_PI_rate_MBps"]-new["physical_PI_rate_MBps"]),.005)
  for row in self.rows.values():
   self.assertEqual(len(row["samples"]),3)
   self.assertTrue(all(s["concurrent_ticks"]>0 for s in row["samples"]))
   self.assertTrue(row["production_INT4_GEMV_repeated_microkernel"])
   self.assertFalse(row["G3_model_weights_from_training_used"])
   self.assertFalse(row["complete_model_decoder_token_speed_measured"])
 def test_heap_headroom_not_qualified_as_complete_decoder_fit(self):
  heap=self.rows["sampled_heap_256KV"]["physical_256kv_sampled_heap"]
  self.assertEqual(heap["observed_peak_used_bytes"],7780752)
  self.assertEqual(heap["observed_min_remaining_bytes"],326088)
  self.assertFalse(heap["actual_complete_decoder_peak_verified"])
if __name__=="__main__":unittest.main()
