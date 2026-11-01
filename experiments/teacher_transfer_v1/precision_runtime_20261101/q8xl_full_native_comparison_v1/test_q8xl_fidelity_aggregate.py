"""No-GPU integrity tests for the source-qualified Q8XL/official Q8/BF16 C1 study."""
from pathlib import Path
import hashlib,json,unittest

HERE=Path(__file__).resolve().parent
HEADER_ORIG="c4b7f6285547cd452ed823cd298cdf33d6dd544a2dc47dc720bbdda77746e303"
HEADER_NEW="a3eb4afcec51bb7d8237f5e94c7db23ae668589a744cad13dd90f8797818531b"
CPP="19ee99e34faa60a48310dea5d5f8ccb717a0f1bf2ebc753def46860afc9595d8"
AGG="d4bb18b650fe6918816fc5874d09e49bebdd4ac6cbb9fc2116c36aa3630df1f4"
OLD_GATE=r"E:\Tensor64\sco301\lfm25_base_vocab16k_heal_gpu1_policy_v2.py"
NEW_GATE=r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py"
OLD_SHA="eabc464736f35e002a5ff70f4121eb921ba8980cebe798583ae41f305f34d0c5"
NEW_SHA="d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354"

def file_hash(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()

class Q8XLProvenance(unittest.TestCase):
 def test_native_inprocess_gate_is_only_repin(self):
  old=HERE/"scorer_admission_header_original_v10.hpp"
  new=HERE/"scorer_admission_header_v11.hpp"
  self.assertEqual(file_hash(old),HEADER_ORIG)
  self.assertEqual(file_hash(new),HEADER_NEW)
  self.assertEqual(file_hash(HERE/"native_scorer_cpp_snapshot.cpp"),CPP)
  old_bytes=old.read_bytes()
  for before,after in ((OLD_GATE,NEW_GATE),(OLD_SHA,NEW_SHA)):
   before=before.encode("ascii");after=after.encode("ascii")
   self.assertEqual(old_bytes.count(before),1)
   old_bytes=old_bytes.replace(before,after)
  self.assertEqual(old_bytes,new.read_bytes())
  rep=json.loads((HERE/"repinned_scorer_receipt.json").read_text())
  self.assertEqual(rep["original_header_sha256"],HEADER_ORIG)
  self.assertEqual(rep["new_header_sha256"],HEADER_NEW)
  self.assertTrue(rep["source_checkout_untouched"])
  self.assertTrue(rep["production_cuda_maya_unmodified"])

 def test_real_native_fidelity_receipt(self):
  resultfile=HERE/"q8xl_q8_bf16_aggregate.json"
  self.assertEqual(file_hash(resultfile),AGG)
  r=json.loads(resultfile.read_text())
  self.assertEqual(r["contexts"],26)
  self.assertEqual(r["positions"],660)
  self.assertEqual(r["ordinary_positions"],639)
  self.assertEqual(r["full_vocab_classes"],128000)
  self.assertEqual(r["qualified_5pct_byte_targets"],{"BF16":606,"Q8_0":606,"Q8_K_XL":606})
  self.assertFalse(r["model_quantization_below_Q8"])
  self.assertFalse(r["synthetic_teacher_used"])
  self.assertTrue(r["gpu1_canonical_lease_released"])
  self.assertTrue(r["DeepSeek_GPU0_preserved"])
  self.assertIn("teacher predictions ONLY",r["scope"])
  self.assertEqual(r["Q8XL_native_device_peak_MiB"],9413)
  self.assertEqual(r["source_full_native_logprob_SHA256"]["Q8_K_XL"],
                   "82a16125b23ea0aa2ddd4c6047849ec236d033dfa2ec6ccedccdaf50a2718f3c")
  q8=r["aggregate"]["KL_BF16_to_Q8_0"]["mean"]
  xl=r["aggregate"]["KL_BF16_to_Q8_K_XL"]["mean"]
  self.assertAlmostEqual(q8,0.013969738667593025,places=12)
  self.assertAlmostEqual(xl,0.013666463189210812,places=12)
  self.assertTrue(0.02<(q8-xl)/q8<0.025)
  self.assertLess(r["aggregate"]["BYTE_L1_BF16_to_Q8_K_XL"]["mean"],
                  r["aggregate"]["BYTE_L1_BF16_to_Q8_0"]["mean"])
  self.assertTrue(.49<r["Q8_K_XL_fraction_positions_lower_KL_than_Q8_0"]<.50)
  self.assertLess(max(r["max_full_mass_error"].values()),5e-5)
  self.assertLess(max(r["max_gold_NLL_error"].values()),1e-4)

 def test_matched_gpu1_forward_pair(self):
  p=HERE/"q8_q8xl_matched_forward_aggregate.json"
  self.assertEqual(file_hash(p),"ceaf534fbc8dcfe50903d0ae221e28016d6f4faa4d03d46214d67fbbf1ad4d11")
  v=json.loads(p.read_text())
  self.assertTrue(v["same_native_runtime_env"])
  self.assertTrue(v["same_v11_admission_event_rules"])
  self.assertTrue(v["fresh_original_Q8_0_reference_replay_byte_identical"])
  self.assertEqual(v["full_native_Q8_0_reference_SHA256"],
                   "97118609f80386510f50008ad0905efad090ad752d853275a29d076e065d7562")
  self.assertEqual(v["Q8_0"]["peak_VRAM_MiB"],9099)
  self.assertEqual(v["Unsloth_Q8_K_XL"]["peak_VRAM_MiB"],9413)
  self.assertEqual(v["Q8_0"]["rows"],660)
  self.assertEqual(v["Unsloth_Q8_K_XL"]["rows"],660)
  self.assertAlmostEqual(v["Q8_0"]["forward_tokens_per_s"],2149.4987,places=3)
  self.assertAlmostEqual(v["Unsloth_Q8_K_XL"]["forward_tokens_per_s"],1848.4059,places=3)
  self.assertTrue(0.85<v["Q8_K_XL_forward_throughput_fraction_of_Q8_0"]<0.87)
  self.assertIn("n=1 each",v["scope"])
  self.assertTrue(v["model_was_not_restarted_Maya"])

if __name__=="__main__":unittest.main()
