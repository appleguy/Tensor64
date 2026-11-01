"""CPU-only checks: publisher metadata, single-GPU rule and VRAM reserve.

No model weights, GPU runtime, leases, or private C1 corpus are accessed.
"""
import hashlib,json,unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
METADATA=HERE/"official_liquidai_quant_metadata.json"
EXPECTED_SHA="4617b019cdc9691f51afe7e52f99dc79617ba2bc26aaf03f0505951ad01747d3"
def rows(model):
    blob=json.loads(METADATA.read_text())
    return {f["filename"]:f for f in blob["model_repos"][model]["files"]}

class SingleGpuQuantPlanTests(unittest.TestCase):
    def test_source_and_independence(self):
        self.assertEqual(hashlib.sha256(METADATA.read_bytes()).hexdigest(),EXPECTED_SHA)
        d=json.loads(METADATA.read_text())
        self.assertTrue(d["single_GPU_per_model"])
        self.assertTrue(d["multi_GPU_tensor_parallel_or_layer_split_forbidden"])
        self.assertTrue(d["8B_remains_primary"])
        self.assertTrue(d["24B_exploratory_only"])
        self.assertTrue(d["no_GPU_leases_touched"])
        self.assertTrue(d["no_model_downloads_or_inference"])
        self.assertFalse(any(f["full_GPU_fit_verified"] for m in d["model_repos"].values()
                             for f in m["files"]))
        self.assertEqual(d["target_minimum_weight_only_unallocated_mib"],6144)
        self.assertEqual(d["preferred_weight_only_unallocated_mib"],8192)

    def test_24b_25_best_candidate(self):
        d=rows("LFM2.5-24B-A2B")
        q5=d["LFM2.5-24B-A2B-Q5_K_M.gguf"]
        q6=d["LFM2.5-24B-A2B-Q6_K.gguf"]
        q8=d["LFM2.5-24B-A2B-Q8_0.gguf"]
        q4=d["LFM2.5-24B-A2B-Q4_K_M.gguf"]
        qad=d["LFM2.5-24B-A2B-QAD-Q4_0.gguf"]
        self.assertTrue(q5["minimum_6GiB_reserve_pass_both"])
        self.assertFalse(q5["preferred_8GiB_reserve_pass_both"])
        self.assertFalse(q6["minimum_6GiB_reserve_pass_both"])
        self.assertFalse(q8["minimum_6GiB_reserve_pass_both"])
        self.assertTrue(q4["preferred_8GiB_reserve_pass_both"])
        self.assertTrue(qad["preferred_8GiB_reserve_pass_both"])
        self.assertTrue(qad["file_size_bytes"]<q4["file_size_bytes"]<q5["file_size_bytes"]<q6["file_size_bytes"])
        self.assertGreater(q5["estimated_weight_only_free_mib_4090"],6144)
        self.assertLess(q5["estimated_weight_only_free_mib_4090"],8192)

    def test_older_24b_is_a_distinct_source(self):
        d=json.loads(METADATA.read_text())
        old=d["model_repos"]["LFM2-24B-A2B"]
        new=d["model_repos"]["LFM2.5-24B-A2B"]
        self.assertNotEqual(old["repo"],new["repo"])
        self.assertNotEqual(old["revision"],new["revision"])
        self.assertTrue(any(x["filename"].endswith("Q5_K_M.gguf") for x in old["files"]))

if __name__=="__main__":
    unittest.main()
