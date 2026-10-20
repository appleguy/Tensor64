#!/usr/bin/env python3
"""Host-only builder and held-out case-verifier tests."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import build_heldout_rom_a_x6_sd_v1 as builder
from scripts import run_heldout_rom_a_x6_sd_v1_physical as runner


class BuilderTests(unittest.TestCase):
    def test_case_sets_and_prompt_protocol(self):
        self.assertEqual(builder.expected_case_ids(1024), ["ctrl_f1024", "engram_sd"])
        self.assertEqual(builder.expected_case_ids(1344), ["x6_f1344"])
        with self.assertRaises(ValueError):
            builder.expected_case_ids(1280)
        prompts = builder.prompt_record(["ctrl_f1024"])["prompts"]
        self.assertEqual(len(prompts), 1)
        self.assertEqual(len(prompts[0]["ids"]), 128)
        self.assertEqual(prompts[0]["ids"], [((i * 37) + 11) % 8192 for i in range(128)])

    def test_patched_builder_uses_family_inputs_and_keeps_toolchain_path(self):
        source = "\n".join([
            "ROOT=Path(__file__).resolve().parents[1]",
            "HARNESS=ROOT/'benchmarks/n64/sol5_pipeline_v1/main.c'",
            "PINNED=[N64+n for n in ['hardware_telemetry.c','hardware_telemetry.h','sc64aux.c','sc64aux.h','crash_recovery.c','crash_recovery.h','rsp/gemv_i4.h']]",
            "    subprocess.run([str(ROOT/'scripts/check_upstream_main_only.sh')],cwd=ROOT,check=True)",
            "inst=a.n64_inst.resolve()",
        ]) + "\n"
        patched = builder.patch_base_builder(source, Path("/repo/Tensor64"))
        self.assertIn("heldout_rom_a_x6_sd_v1/main.c", patched)
        self.assertIn("sd_probe_geometry.h", patched)
        self.assertNotIn("check_upstream_main_only.sh", patched)
        self.assertIn("inst=a.n64_inst", patched)
        self.assertNotIn("inst=a.n64_inst.resolve()", patched)


class CaseVerifierTests(unittest.TestCase):
    def _telemetry(self, ffn: int) -> tuple[dict, dict, str]:
        case_ids = builder.expected_case_ids(ffn)
        case_rows = []
        path_rows = []
        sd_rows = []
        prompts = []
        for i, case_id in enumerate(case_ids):
            sd_ticks = 37 if case_id == "engram_sd" else 0
            compute = 100 + i
            case_rows.append(
                f"T64BENCH,CASE_TOTAL,case={case_id},prompt_index={i},context=128,"
                f"prompt_tokens=128,gen_tokens=1,compute_ticks={compute},sd_ticks={sd_ticks},"
                f"total_ticks={compute + sd_ticks},pi_bytes_per_token=0,pi_mb_per_s=NA,"
                "pi_wait_ticks=0,rdram_highwater_bytes=7000000"
            )
            path_rows.append(
                f"T64BENCH,GEMV_PATHS,case={case_id},cached_act_gemvs=55,"
                f"streamed_act_gemvs=12,streamed_act_cols={ffn},overlay=scaled_gemv_cached_wait"
            )
            is_sd = case_id == "engram_sd"
            sd_rows.append(
                f"T64BENCH,SD_READS,case={case_id},engram_compute=absent,read_only=1,"
                f"reads={8 if is_sd else 0},bytes={4096 if is_sd else 0},ticks={sd_ticks},"
                f"checksum={'1234abcd' if is_sd else '00000000'}"
            )
            prompts.append({"decode_ticks": compute})
        geometry = (
            ["T64BENCH,SD_GEOMETRY,layout=1,first_lba=2048,last_lba=999999,declared_sectors=997952,read_only=1"]
            if ffn == 1024 else []
        )
        return ({"case_ids": case_ids, "ffn": ffn}, {"prompts": prompts},
                "\n".join(case_rows + path_rows + sd_rows + geometry) + "\n")

    def test_control_and_sd_case_rows(self):
        meta, base, payload_text = self._telemetry(1024)
        fake_payload = {"sram_payload_bytes": len(payload_text)}
        with patch.object(runner, "read_crc_checked_payload", return_value=(payload_text, fake_payload)), \
             patch.object(Path, "read_bytes", return_value=b"fixture"):
            report = runner.verify_case_rows(Path("capture.sav"), meta, base)
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["case_rows"][1]["case"], "engram_sd")
        self.assertEqual(report["sram_payload_bytes"], len(payload_text))

    def test_x6_requires_1344_streamed_activation_width(self):
        meta, base, payload_text = self._telemetry(1344)
        with patch.object(runner, "read_crc_checked_payload",
                          return_value=(payload_text, {"sram_payload_bytes": len(payload_text)})), \
             patch.object(Path, "read_bytes", return_value=b"fixture"):
            report = runner.verify_case_rows(Path("capture.sav"), meta, base)
        self.assertEqual(report["gemv_paths"][0]["streamed_act_cols"], "1344")
        bad = payload_text.replace("streamed_act_cols=1344", "streamed_act_cols=1024")
        with patch.object(runner, "read_crc_checked_payload",
                          return_value=(bad, {"sram_payload_bytes": len(bad)})), \
             patch.object(Path, "read_bytes", return_value=b"fixture"):
            with self.assertRaisesRegex(ValueError, "GEMV cached/streamed-ACT"):
                runner.verify_case_rows(Path("capture.sav"), meta, base)

    def test_sd_count_mismatch_rejected(self):
        meta, base, payload_text = self._telemetry(1024)
        bad = payload_text.replace("reads=8,bytes=4096", "reads=7,bytes=3584")
        with patch.object(runner, "read_crc_checked_payload",
                          return_value=(bad, {"sram_payload_bytes": len(bad)})), \
             patch.object(Path, "read_bytes", return_value=b"fixture"):
            with self.assertRaisesRegex(ValueError, "SD reads/token"):
                runner.verify_case_rows(Path("capture.sav"), meta, base)


if __name__ == "__main__":
    unittest.main()
