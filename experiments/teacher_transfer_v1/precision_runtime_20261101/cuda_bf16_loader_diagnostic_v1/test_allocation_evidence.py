"""CPU-only replay of versioned CUDA/real GGML allocator evidence, no GPU."""
from pathlib import Path
import hashlib,json,unittest
HERE=Path(__file__).resolve().parent
PINS={
 "cuda129_direct_receipt.json":"29dd442b760418bbd2616b5c4d4b455cb89905f0187433f31da56ed8bc1d3fbe",
 "cuda124_direct_receipt.json":"b54a503106f416f36fd01d0dbf51656c88eb3b20def74985c5359cb9590660c8",
 "cuda124_managed_receipt.json":"3a4f9f3120a0975ed7e0bc9dec4ffc7e3720f08144808a6c27303621b9a3adeb",
 "ggml_cuda124_native_buffer_receipt.json":"225cc869af18b579fc06f9f0826ebb0bcfca1967360de6d005d8f66eeffab506",
}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
class NativeCudaBf16AllocationEvidence(unittest.TestCase):
 def evidence(self,name):
  path=HERE/name
  self.assertEqual(sha(path),PINS[name])
  return json.loads(path.read_text())
 def test_both_native_runtime_malloc_and_managed_memory(self):
  for name in ("cuda129_direct_receipt.json","cuda124_direct_receipt.json","cuda124_managed_receipt.json"):
   x=self.evidence(name)
   self.assertEqual(x["GPU_UUID"],"GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9")
   self.assertEqual(x["baseline"]["free_mib"],23040)
   self.assertEqual(x["after_all_cleanup"]["free_mib"],23040)
   self.assertEqual([r["GiB"] for r in x["single_trials"]],[16,12,8])
   self.assertTrue(all(r["code"]==0 and r["cudaFree_code"]==0 for r in x["single_trials"]))
   self.assertTrue(all(r["first_page_memset_code"]==0 for r in x["single_trials"]))
   self.assertGreaterEqual(x["single_trials"][0]["free_during_mib"],6144)
   self.assertFalse(x["model_loaded"])
   self.assertFalse(x["GPU2_used"])
   self.assertEqual(x["chunks_1GiB"],[])
   # Zero chunk trials because single allocation succeeded, NOT chunk failure.
 def test_real_exported_ggml_cuda_backend_allocator(self):
  r=self.evidence("ggml_cuda124_native_buffer_receipt.json")
  self.assertEqual(r["GPU1_UUID"],"GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9")
  self.assertEqual(r["baseline_free_mib"],23040)
  self.assertEqual(r["after_cleanup_free_mib"],23040)
  self.assertEqual([s["GiB"] for s in r["ggml_allocations"]],[16,12,8])
  self.assertTrue(all(s["ggml_alloc_success"] for s in r["ggml_allocations"]))
  self.assertTrue(all(s["released_free_mib"]==23040 for s in r["ggml_allocations"]))
  self.assertGreaterEqual(r["ggml_allocations"][0]["free_after_attempt_mib"],6144)
  self.assertIsNone(r["direct_cuda_malloc16_if_failed"])
  self.assertTrue(r["no_teacher_model_loaded"])
  self.assertTrue(r["GPU2_idle_independent"])
  self.assertTrue(r["GPU0_DeepSeek_preserved"])
  self.assertEqual(r["full_source_SHA256"]["ggml-cuda.dll"],
    "aa1a76dccd86928dcea2a7328360ff7ca4ba4df0538f2d8c9921b5344ae2b988")
if __name__=="__main__":
 unittest.main()
