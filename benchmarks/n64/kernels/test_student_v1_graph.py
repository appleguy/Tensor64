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

from student_v1_graph import (Binary32KVWindow, run_attention_step,
                              run_embedding_norm_qkv)
from student_v1_graph_oracle import evaluate, evaluate_attention
from student_v1_manifest import read_manifest
from student_v1_synthetic import write_artifact


ROOT = Path(__file__).resolve().parent


def _build_qualified_primitives(out: Path) -> None:
    compiler = "cc"
    if platform.system() == "Darwin":
        flags = ["-dynamiclib"]
    else:
        flags = ["-shared", "-fPIC"]
    command = [compiler, "-std=c11", "-O2", "-ffp-contract=off", "-fno-fast-math",
               *flags, "-I", str(ROOT),
               str(ROOT / "norm_quant.c"), str(ROOT / "gemv_i4.c"), "-lm", "-o", str(out)]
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


if __name__ == "__main__":
    unittest.main()
