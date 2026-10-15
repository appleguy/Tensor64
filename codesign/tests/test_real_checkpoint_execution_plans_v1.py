"""Checks anchored to real pinned packed N64 checkpoints and exact HF headers."""
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pack = load("codesign/tools/real_checkpoint_execution_plan_v1.py", "real_pack_plan")
hf = load("codesign/tools/hf_real_checkpoint_shape_rooflines_v1.py", "real_hf_headers")


class RealCheckpointPlansTest(unittest.TestCase):
    def test_falcon_pack_directory_and_config(self):
        p = pack.build_plan("falcon-h1-90m", pack.SPECS["falcon-h1-90m"])
        self.assertEqual(p["checkpoint_parameters"], 91_131_072)
        self.assertEqual(p["pack_bytes"], 52_104_960)
        self.assertEqual(p["actual_packed_tensors"], 217)
        self.assertEqual(p["geometry"]["layers"], 24)
        self.assertEqual(p["pack_format"], "T64FHM01")
        self.assertTrue(p["decoder_pack_compatible"])
        self.assertGreater(p["per_token_mac_logical"], 80_000_000)
        self.assertLess(p["streaming_schedule"]["total_stream_bytes_excluding_pin"],
                        p["streaming_schedule"]["total_full_stream_bytes"])

    def test_real_smollm2_original_tensor_matches_pack(self):
        p = pack.build_plan("smollm2-135m", pack.SPECS["smollm2-135m"])
        self.assertEqual(p["checkpoint_parameters"], 134_515_008)
        self.assertEqual(p["actual_packed_tensors"], 211)
        self.assertEqual(p["per_token_matmul_invocations"], 211)
        self.assertEqual(p["pack_format"], "T64SMF01")
        self.assertFalse(p["decoder_pack_compatible"])
        self.assertIn("pack_format_incompatible", p["deployment_blockers"][0])
        self.assertIn("exceeds_64MiB", p["deployment_blockers"][1])
        self.assertEqual(p["real_safetensors_source_check"],
                         "all packed matrix shapes independently matched")

    def test_ibm_checkpoint_header_and_state_exceeds_rdram(self):
        p = self._public("ibm-granite-4h-350m")
        self.assertEqual(p["checkpoint_parameters"], 340_332_224)
        self.assertEqual(p["tensor_count"], 370)
        self.assertEqual(p["architecture"]["layer_counts"], {"mamba": 28, "attention": 4})
        self.assertEqual(p["architecture"]["number_of_experts"], 0)
        self.assertEqual(p["resident_state_memory"]["BF16_Mamba_state_bytes"],
                         28 * 48 * 32 * 128 * 2)
        self.assertTrue(p["resident_state_memory"]["BF16_state_alone_exceeds_8MiB"])

    def test_liquid_checkpoint_has_finite_conv_not_mamba(self):
        p = self._public("liquid-lfm25-230m")
        self.assertEqual(p["checkpoint_parameters"], 229_693_184)
        self.assertEqual(p["tensor_count"], 132)
        self.assertEqual(p["architecture"]["layer_counts"], {"conv": 8, "full_attention": 6})
        self.assertEqual(p["resident_state_memory"]["BF16_Mamba_state_bytes"], 0)
        self.assertEqual(p["resident_state_memory"]["BF16_KV_bytes"], 3_145_728)
        self.assertEqual(p["resident_state_memory"]["BF16_convolution_history_bytes"], 49_152)

    def test_mamba_checkpoint_pure_ssm(self):
        p = self._public("mamba-130m")
        self.assertEqual(p["checkpoint_parameters"], 129_135_360)
        self.assertEqual(p["tensor_count"], 242)
        self.assertEqual(p["architecture"]["layer_counts"], {"mamba": 24})
        self.assertEqual(p["resident_state_memory"]["BF16_KV_bytes"], 0)
        self.assertTrue(p["group64_unconverted_hypothesis"]["matrix_input_not_multiple64"])
        self.assertFalse(any(n.endswith(".A_log") for n in p["operator_mapping"]["linear"]))
        self.assertEqual(len(p["operator_mapping"]["per_layer_unmapped_graph"]), 24)

    def test_layer_graph_matches_pinned_ibm_liquid_tensor_inventory(self):
        for key, count in (("ibm-granite-4h-350m", 32), ("liquid-lfm25-230m", 14)):
            p = self._public(key)
            graph = p["operator_mapping"]["per_layer_unmapped_graph"]
            self.assertEqual(len(graph), count)
            self.assertEqual(sum(len(x["projection_ops"]) for x in graph),
                             len(p["operator_mapping"]["linear"]))
            self.assertIsNone(graph[0]["sequential_after"])
            self.assertEqual(graph[-1]["sequential_after"], count - 2)
            self.assertTrue(all(x["unmapped_semantic_ops"] for x in graph))

    def test_g64_matrix_byte_formula_and_missing_timing(self):
        self.assertEqual(hf.group64_matrix_bytes([8, 64]), 8 * 36)
        self.assertEqual(hf.group64_matrix_bytes([8, 65]), 8 * 72)
        p = self._public("ibm-granite-4h-350m")
        self.assertIsNone(p["full_model_timing_prediction"])
        self.assertIsNone(p["physical_model_decode_measurement"])
        self.assertFalse(p["valid_for_general_simulator_accuracy_claims"])

    def _public(self, key: str) -> dict:
        source = json.loads((hf.SOURCE / hf.MODELS[key]).read_text())
        header = json.loads((hf.DEST / f"{key}.safetensors-header.json").read_text())
        self.assertEqual(header["revision"], source["revision"])
        self.assertEqual(sum(x["parameters"] for x in header["tensors"]),
                         source["parameters_from_checkpoint_safetensors"])
        return hf.plan(source, header)


if __name__ == "__main__":
    unittest.main()
