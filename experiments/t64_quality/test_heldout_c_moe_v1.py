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


class HeldoutCMoeProgressSourceTests(unittest.TestCase):
    def test_main_has_usb_progress_and_build_time_counts(self):
        main = (ROOT / "benchmarks/n64/heldout_c_moe_v1/main.c").read_text()
        self.assertIn("#define T64_MOE_REPS 3", main)
        self.assertIn("#define T64_MOE_PROMPTS 5", main)
        self.assertIn("rep<T64_MOE_REPS", main)
        self.assertIn("p<T64_MOE_PROMPTS", main)
        self.assertIn('"start"', main)
        self.assertIn('"end"', main)
        self.assertIn("(i+1)%32==0", main)
        run_case = main.split("static int run_case(")[1].split("int main(void)")[0]
        timed = run_case.split("start=ticks()")[1]
        for end in timed.split("end=ticks()")[:-1]:
            self.assertNotIn("MOEP", end)
            self.assertNotIn("moe_progress", end)
        self.assertNotIn("hwtelemetry_logf(\"MOEP", main)
        builder_src = (ROOT / "scripts/build_heldout_c_moe_v1.py").read_text()
        self.assertIn("#define T64_MOE_REPS {reps}", builder_src)
        self.assertIn("#define T64_MOE_PROMPTS {prompt_count}", builder_src)

    def test_expected_header_covers_only_used_reps_and_prompts(self):
        rows = [{"case": c, "rep": "0", "prompt": str(p), "gen": str(j), "id": "1",
                 "vector_crc": "00000001", "logit_crc": "00000002"}
                for c in ("ctrl_resident", "x3_moe8", "x4_moe32", "x3_moe8_sd8") for p in range(5) for j in range(3)]
        header = builder.make_expected_header(rows, 2, 1).decode()
        self.assertIn("#define T64_MOE_REPS 1", header)
        self.assertIn("#define T64_MOE_PROMPTS 2", header)
        self.assertIn("heldout_expected[4][1][2][3]", header)


class HeldoutCMoeCountContractTests(unittest.TestCase):
    def test_counts_must_be_in_manifest_and_in_range(self):
        for bad in ({}, {"repetitions_per_case": 4, "prompt_count": 5}, {"repetitions_per_case": 1, "prompt_count": 0},
                    {"repetitions_per_case": 1, "prompt_count": 6}):
            with self.assertRaises(ValueError):
                verifier._counts(bad)
        self.assertEqual(verifier._counts({"repetitions_per_case": 1, "prompt_count": 2}), (1, 2))

    @unittest.skipUnless(BUILD.is_dir(), "set T64_HELDOUT_C_MOE_BUILD to the private ROM build directory")
    def test_built_manifest_counts_match_oracle_rows(self):
        meta = json.loads((BUILD / "manifest.json").read_text())
        expected = json.loads((BUILD / "expected.json").read_text())
        reps, prompts = verifier._counts(meta)
        self.assertEqual(len(expected["results"]), 4 * prompts * 3)
        self.assertEqual(meta["usb_progress"], "MOEP debugf lines (v2.1)")
        self.assertEqual(max(int(r["prompt"]) for r in expected["results"]) + 1, prompts)
        header = (BUILD / "source/benchmarks/n64/e2e_decoder_v1/heldout_expected.h").read_text()
        self.assertIn(f"#define T64_MOE_REPS {reps}", header)
        self.assertIn(f"#define T64_MOE_PROMPTS {prompts}", header)

class HeldoutCMoeSdBootSourceTests(unittest.TestCase):
    def test_sd_check_runs_at_boot_with_named_errors(self):
        root = Path(__file__).resolve().parents[2]
        main = (root / "benchmarks/n64/heldout_c_moe_v1/main.c").read_text()
        for name in ("ERROR,sd_cart_init", "ERROR,sd_card_init", "ERROR,sd_geometry,lba0_read", "ERROR,sd_geometry,range_not_covered"):
            self.assertIn(name, main)
        self.assertIn("cart_init()", main)
        self.assertLess(main.index("if(!sd_geometry_check())goto failed;\n"), main.index("for(unsigned rep=0;rep<T64_MOE_REPS"))
        telemetry = (root / "benchmarks/n64/hardware_telemetry.c").read_text()
        self.assertIn('strncmp(line, "ERROR,", 6)', telemetry)


class HeldoutCMoeStageNameTests(unittest.TestCase):
    def test_verifier_stages_match_staged_core(self):
        import os, re
        build = os.environ.get("T64_HELDOUT_C_MOE_BUILD")
        if not build:
            self.skipTest("set T64_HELDOUT_C_MOE_BUILD")
        core = (Path(build) / "source/benchmarks/n64/e2e_decoder_v1/e2e_core.c").read_text()
        body = re.search(r"e_stage_names\[S_NSTAGE\]\s*=\s*\{(.*?)\};", core, re.S).group(1)
        from experiments.t64_quality.verify_heldout_c_moe_v1 import STAGES
        self.assertEqual(tuple(re.findall(r'"([a-z_]+)"', body)), STAGES)


if __name__ == "__main__":
    unittest.main()
