"""HOST-only tests for the independent Student v1 resident graph."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
import unittest
from pathlib import Path
import math
import struct

from student_v1_graph import (Binary32KVWindow, LookaheadRouteState,
                              linear_f32_c, router_logits, router_softmax,
                              run_attention_step, run_embedding_norm_qkv,
                              run_resident_20, run_scale_route_fixture,
                              sha256_f32)
from student_v1_graph_oracle import (evaluate, evaluate_attention,
                                     evaluate_linear_fixture,
                                     evaluate_resident_20,
                                     evaluate_router_fixtures,
                                     evaluate_scale_route_fixture)
from student_v1_manifest import read_manifest
from student_v1_synthetic import write_artifact


ROOT = Path(__file__).resolve().parent


def _build_qualified_primitives(out: Path) -> None:
    compiler = "cc"
    if platform.system() == "Darwin":
        flags = ["-dynamiclib"]
    else:
        flags = ["-shared", "-fPIC"]
    command = [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
               "-ffp-contract=off", "-fno-fast-math",
               *flags, "-I", str(ROOT),
               str(ROOT / "norm_quant.c"), str(ROOT / "gemv_i4.c"),
               str(ROOT / "student_v1_router.c"),
               str(ROOT / "student_v1_linear_order.c"), "-lm", "-o", str(out)]
    subprocess.run(command, check=True, cwd=ROOT)


class ResidentGraph3aTests(unittest.TestCase):
    def test_synthetic_one_token_embedding_norm_and_qkv_bits(self) -> None:
        expected_doc = json.loads((ROOT / "student_v1_graph_expected.json").read_text())
        expected = expected_doc["outputs_sha256"]
        self.assertEqual(expected_doc["fixture"], "synthetic-resident-3a")
        self.assertEqual(set(expected), {"embedding", "rmsnorm", "q_proj", "k_proj", "v_proj"})

        with tempfile.TemporaryDirectory(prefix="student-v1-3a-") as temp:
            root = Path(temp)
            manifest_path = write_artifact(root / "artifact")
            manifest = read_manifest(manifest_path)
            self.assertTrue(manifest["fixture_label"].startswith("HOST / ANALYTIC / UNCLEAN"))
            library = root / ("libstudent_v1_primitives.dylib" if platform.system() == "Darwin"
                              else "libstudent_v1_primitives.so")
            _build_qualified_primitives(library)

            oracle_hashes = evaluate(manifest_path)
            result = run_embedding_norm_qkv(manifest_path, library)
            self.assertEqual(result["sha256"], expected)
            self.assertEqual(oracle_hashes, expected)
            for name in expected:
                self.assertEqual(result["sha256"][name], oracle_hashes[name], name)

            manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            self.assertEqual(len(manifest_digest), 64)

    def test_binary32_gqa_attention_first_four_positions(self) -> None:
        expected_doc = json.loads((ROOT / "student_v1_attention_expected.json").read_text())
        expected = expected_doc["outputs_sha256"]
        self.assertEqual(expected_doc["fixture"], "synthetic-resident-3b-first-four-positions")
        self.assertEqual(len(expected), 20)

        with tempfile.TemporaryDirectory(prefix="student-v1-3b-") as temp:
            root = Path(temp)
            manifest_path = write_artifact(root / "artifact")
            library = root / ("libstudent_v1_primitives.dylib" if platform.system() == "Darwin"
                              else "libstudent_v1_primitives.so")
            _build_qualified_primitives(library)
            state = Binary32KVWindow()
            actual: dict[str, str] = {}
            for position in range(4):
                projected = run_embedding_norm_qkv(manifest_path, library, position)["outputs"]
                step = run_attention_step(projected["q_proj"], projected["k_proj"],
                                          projected["v_proj"], position, state)
                self.assertEqual(step["visible_positions"], list(range(position + 1)))
                for name, digest in step["sha256"].items():
                    actual[f"pos{position}.{name}"] = digest
                for _, key, value in state.visible(position):
                    for item in key + value:
                        self.assertTrue(math.isfinite(item))
                        self.assertEqual(struct.unpack(">f", struct.pack(">f", item))[0], item)
            oracle_hashes = evaluate_attention(manifest_path)
            self.assertEqual(actual, expected)
            self.assertEqual(oracle_hashes, expected)
            self.assertEqual(len(state), 4)
            self.assertEqual(state.capacity, 256)

    def test_linear_order_f32_scalar_portable_c_and_numpy_backend(self) -> None:
        import numpy as np

        fixture_path = ROOT / "student_v1_linear_order_fixture.json"
        fixture = json.loads(fixture_path.read_text())
        expected = fixture["expected"]
        oracle = evaluate_linear_fixture(fixture_path)
        with tempfile.TemporaryDirectory(prefix="student-v1-linear-") as temp:
            library = Path(temp) / ("libstudent_v1_primitives.dylib" if platform.system() == "Darwin"
                                    else "libstudent_v1_primitives.so")
            _build_qualified_primitives(library)
            weights = fixture["weights_output_major"]
            weights_backend = np.asarray(weights, dtype=np.float32).reshape(3, 4)
            for label, key in (("singleton", "singleton_inputs"),
                               ("multi_token", "multi_token_inputs")):
                inputs = fixture[key]
                tokens = len(inputs) // fixture["input_width"]
                c_outputs = linear_f32_c(inputs, weights, tokens, 4, 3, library)
                self.assertEqual(sha256_f32(c_outputs), oracle[label]["sha256"])
                self.assertEqual(oracle[label]["sha256"], expected[f"{label}_sha256"])
                backend = (np.asarray(inputs, dtype=np.float32).reshape(tokens, 4)
                           @ weights_backend.T).reshape(-1).tolist()
                numpy_matches = sha256_f32(backend) == oracle[label]["sha256"]
                self.assertEqual(numpy_matches, expected["numpy_matmul_matches_scalar"])

    def test_router_ties_raw_gate_and_lookahead_shift(self) -> None:
        expected = json.loads((ROOT / "student_v1_router_expected.json").read_text())
        oracle = evaluate_router_fixtures()
        self.assertEqual(oracle, {key: expected[key] for key in oracle})
        width = 512
        experts = 10

        def classify(source: list[float], weights: list[float]) -> dict:
            logits = router_logits(source, weights, experts)
            probabilities, selected, raw_gate, version = router_softmax(logits)
            return {
                "expert": selected,
                "logits_sha256": sha256_f32(logits),
                "probabilities_sha256": sha256_f32(probabilities),
                "raw_gate_bits": struct.unpack(">I", struct.pack(">f", raw_gate))[0],
                "math_version": version,
            }

        equal_weights = [0.0] * (experts * width)
        equal = classify([0.0] * width, equal_weights)
        expected_equal = expected["router-equal-logits-raw-gate"]
        self.assertEqual({k: v for k, v in equal.items() if k != "math_version"}, expected_equal)
        self.assertEqual(equal["expert"], 0)
        self.assertEqual(equal["raw_gate_bits"], 0x3DCCCCCD)

        weights = [0.0] * (experts * width)
        weights[0] = 1.0
        weights[width] = 1.0
        weights[width + 1] = 2.0 ** -23
        default = [0.0] * width
        early0 = [0.0] * width
        early0[0] = 1.0
        early1 = list(early0)
        early1[1] = 1.0

        state = LookaheadRouteState(default)
        observed = {"document_start": classify(state.source(), weights)}
        state.stage_early(early0)
        state.commit()
        observed["token1_uses_token0_early"] = classify(state.source(), weights)
        state.stage_early(early1)
        state.abort()
        after_abort = classify(state.source(), weights)
        self.assertEqual(after_abort["expert"], observed["token1_uses_token0_early"]["expert"])
        state.stage_early(early1)
        state.commit()
        observed["token2_after_token1_commit"] = classify(state.source(), weights)
        expected_shift = expected["router-near-margin-lookahead-shift"]
        for key, value in observed.items():
            self.assertEqual({k: v for k, v in value.items() if k != "math_version"},
                             expected_shift[key])
            self.assertEqual(value["math_version"], "student-v1-decimal-120-rational-rn32-v1")

        with tempfile.TemporaryDirectory(prefix="student-v1-router-switch-") as temp:
            library = Path(temp) / ("libstudent_v1_primitives.dylib" if platform.system() == "Darwin"
                                    else "libstudent_v1_primitives.so")
            _build_qualified_primitives(library)
            host_probs, host_expert, _, host_version = router_softmax(
                [0.0] * experts, backend="host-libm-expf", primitive_library=library)
            self.assertEqual(host_expert, 0)
            self.assertEqual(host_version, "student-v1-host-libm-expf-1")
            self.assertEqual(len(host_probs), experts)

    def test_scale_route_uses_direct_scale_early_source(self) -> None:
        expected_doc = json.loads((ROOT / "student_v1_router_expected.json").read_text())
        expected = expected_doc["scale-route"]
        with tempfile.TemporaryDirectory(prefix="student-v1-scale-route-") as temp:
            root = Path(temp)
            manifest_path = write_artifact(root / "artifact")
            library = root / ("libstudent_v1_primitives.dylib" if platform.system() == "Darwin"
                              else "libstudent_v1_primitives.so")
            _build_qualified_primitives(library)
            actual = run_scale_route_fixture(manifest_path, library)
            oracle = evaluate_scale_route_fixture(manifest_path)
            actual_fixture = {key: actual[key] for key in expected}
            self.assertEqual(actual_fixture, expected)
            self.assertEqual(oracle, expected)
            self.assertEqual(actual["math_version"], "student-v1-decimal-120-rational-rn32-v1")

    def test_twenty_effective_steps_match_scalar_oracle(self) -> None:
        expected = json.loads((ROOT / "student_v1_resident_20_expected.json").read_text())
        self.assertEqual(expected["fixture"], "synthetic-resident-20-effective-steps")
        with tempfile.TemporaryDirectory(prefix="student-v1-3c-") as temp:
            root = Path(temp)
            manifest_path = write_artifact(root / "artifact")
            library = root / ("libstudent_v1_primitives.dylib" if platform.system() == "Darwin"
                              else "libstudent_v1_primitives.so")
            _build_qualified_primitives(library)
            actual = run_resident_20(manifest_path, library)
            oracle = evaluate_resident_20(manifest_path)

            self.assertEqual(actual["effective_steps"], expected["effective_steps"])
            self.assertEqual(actual["residual_sha256"], expected["residual_sha256"])
            self.assertEqual(actual["residual_sha256"], oracle["residual_sha256"])
            self.assertEqual([step["residual_sha256"] for step in actual["trace"]],
                             expected["step_residual_sha256"])
            self.assertEqual(actual["trace"], oracle["trace"])
            self.assertEqual(actual["route_entries"], oracle["route_entries"])
            self.assertEqual([entry["expert"] for entry in actual["route_entries"]],
                             expected["route_expert_ids"])
            self.assertEqual([entry["raw_gate_bits"] for entry in actual["route_entries"]],
                             expected["route_raw_gate_bits"])
            self.assertEqual(len(actual["route_entries"]), 10)
            self.assertEqual(len(actual["trace"]), 20)
            for layer in range(10):
                pair = actual["trace"][2 * layer:2 * layer + 2]
                self.assertEqual(pair[0]["route_expert"], pair[1]["route_expert"])
                self.assertEqual(pair[0]["raw_gate_bits"], pair[1]["raw_gate_bits"])


if __name__ == "__main__":
    unittest.main()
