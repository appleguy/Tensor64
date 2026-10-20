"""Host-only builder and strict-verifier checks for held-out C MoE."""
from __future__ import annotations

import json
import importlib.util
import os
from pathlib import Path
import unittest

from scripts import build_heldout_c_moe_v1 as builder
from experiments.t64_quality import verify_heldout_c_moe_v1 as verifier
from scripts.verify_grouped_stream_physical import read_crc_checked_payload

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("T64_HELDOUT_C_MOE_BUILD", "/nonexistent"))


class HeldoutCMoeBuilderTests(unittest.TestCase):
    def test_expert_bank_is_deterministic_and_has_three_matrix_tiles(self):
        a = builder.expert_bank(0xC100)
        self.assertEqual(len(a), 417_792)
        self.assertEqual(a, builder.expert_bank(0xC100))
        self.assertNotEqual(a, builder.expert_bank(0xC101))
        matrix_bytes = 512 * 512 // 2 + (512 * 512 // 64) * 2
        self.assertEqual(matrix_bytes, 139_264)
        self.assertEqual(len(a), 3 * matrix_bytes)
        first_scales = a[131_072:131_072 + 1_024]
        self.assertEqual(a[131_072:139_264], first_scales * 8)

    def test_router_contract_is_signed_int8_layer_expert_hidden(self):
        router = builder.router_blob(0xC0FFEE)
        self.assertEqual(len(router), 3 * 32 * 512)
        self.assertTrue(all(-4 <= (x if x < 128 else x - 256) <= 4 for x in router))
        self.assertEqual(router, builder.router_blob(0xC0FFEE))

    def test_candidate_plan_describes_the_built_context_and_traffic(self):
        plan = json.loads((ROOT / "codesign/tools/heldout_c_moe_plan_v1.json").read_text())
        self.assertEqual([x["id"] for x in plan], ["C_" + x for x in verifier.CASES])
        for item in plan:
            ext = item["extensions"]
            self.assertEqual((ext["context_tokens"], ext["prompt_tokens"], ext["generated_tokens"]), (128, 126, 3))
            self.assertEqual(ext["sd_random_reads_per_token"], 8 if item["id"] == "C_x3_moe8_sd8" else 0)

    def test_capacity_candidates_geometry_accepts_all_four_entries(self):
        script = ROOT / "codesign/tools/capacity_candidates_v1.py"
        spec = importlib.util.spec_from_file_location("capacity_candidates_v1", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        plan = json.loads((ROOT / "codesign/tools/heldout_c_moe_plan_v1.json").read_text())
        for item in plan:
            item["config"] = {**module._config(), **item["config"]}
            geometry = module.candidate_geometry(item)
            self.assertEqual((geometry["d"], geometry["layers"], geometry["total_loops"]), (512, 3, 4))

    @unittest.skipUnless(BUILD.is_dir(), "set T64_HELDOUT_C_MOE_BUILD to the private ROM build directory")
    def test_built_rom_manifest_and_ranges_validate(self):
        report = verifier.validate_build(BUILD)
        self.assertEqual(report["status"], "valid_build_only")
        self.assertEqual(report["expert_bank_count"], 96)
        self.assertLess(report["rom_bytes"], report["cart_limit_bytes"])


class HeldoutCMoeVerifierTests(unittest.TestCase):
    def test_crc_envelope_rejects_truncated_sram(self):
        with self.assertRaises(ValueError):
            read_crc_checked_payload(b"short")

    @unittest.skipUnless(BUILD.is_dir(), "set T64_HELDOUT_C_MOE_BUILD to the private ROM build directory")
    def test_strict_verifier_rejects_noncapture_input(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix="heldout-c-moe-test-") as temp:
            bad = Path(temp) / "empty.sav"
            bad.write_bytes(bytes(32_768))
            with self.assertRaises(ValueError):
                verifier.verify(BUILD, bad)


if __name__ == "__main__":
    unittest.main()
