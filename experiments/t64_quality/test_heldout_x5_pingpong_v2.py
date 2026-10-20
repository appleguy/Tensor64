"""Host-only builder and strict-verifier tests for held-out X5 ping-pong."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

from scripts.build_heldout_x5_pingpong_v2 import generate_inputs, patch_core, patch_header
from experiments.t64_quality.verify_heldout_x5_pingpong_capture_v2 import CASE_IDS, STAGES, verify
from scripts.build_sol5_pipeline_v1 import profile_core

ROOT = Path(__file__).resolve().parents[2]
MAGIC = b"T64HW02\x00"
DONE = 0x444F4E45
ROM_BUILD = "heldout_x5_pingpong_v2.z64"
ELF_BUILD = "heldout_x5_pingpong_v2.elf"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class HeldoutX5BuilderTests(unittest.TestCase):
    def test_grouped_core_transform_uses_group_major_loops(self):
        h = subprocess.check_output(["git", "show", "8e73370:benchmarks/n64/e2e_decoder_v1/e2e_core.h"], cwd=ROOT, text=True)
        c = subprocess.check_output(["git", "show", "8e73370:benchmarks/n64/e2e_decoder_v1/e2e_core.c"], cwd=ROOT, text=True)
        patched_h, patched_c = patch_header(h), patch_core(profile_core(c))
        self.assertIn("unsigned n_layers, n_groups, loops_per_group[2]", patched_h)
        self.assertIn("for (unsigned g = 0; g < m->n_groups; ++g)", patched_c)
        self.assertIn("step_base += m->loops_per_group[g] * layers_per_group", patched_c)
        self.assertIn("if (m->is_streamed && be->stream_group", patched_c)
        self.assertIn("if (m->is_streamed && be->prepare_layer", patched_c)
        self.assertIn("TICK(s, S_NORM, {", patched_c)

    def test_sol5_cached_wait_overlay_is_the_staged_gemv_source(self):
        builder = (ROOT / "scripts/build_heldout_x5_pingpong_v2.py").read_text()
        main = (ROOT / "benchmarks/n64/heldout_x5_pingpong_v2/main.c").read_text()
        self.assertIn("rsp_gemv_pipeline_cached_wait.S", builder)
        self.assertNotIn("resident_block_rsp_v2", builder)
        self.assertIn("library=video_cached_wait_build1", main)
        self.assertIn("static bool stream_prepare_layer", main)
        self.assertIn("X5_LAYER_BOUNDARY", main)

    def test_async_stream_uses_physical_rom_address(self):
        main = (ROOT / "benchmarks/n64/heldout_x5_pingpong_v2/main.c").read_text()
        self.assertIn("image->rom_addr = rom_alias & 0x1fffffffu", main)
        self.assertIn("dma_read_async(dst, im->rom_addr + im->layer_off[layer], bytes)", main)

    def test_deterministic_inputs_and_group_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / "prompts.json"
            prompts.write_text(json.dumps({"prompts": [{"ids": [1, 2, 3, 4]}]}))
            first = generate_inputs(20261019, prompts)
            second = generate_inputs(20261019, prompts)
        for key in ("control", "x5_full", "x5_resident", "x5_core_a", "x5_core_b", "prompts"):
            self.assertEqual(first[key], second[key], key)
        self.assertEqual(struct.unpack_from(">I", first["control"], 8)[0], 50)
        self.assertEqual(struct.unpack_from(">I", first["x5_full"], 8)[0], 92)
        lengths = []
        for blob in (first["x5_core_a"], first["x5_core_b"]):
            self.assertEqual(blob[:8], b"T64X5G01")
            self.assertEqual(struct.unpack_from(">I", blob, 8)[0], 3)
            for layer in range(3):
                offset, size = struct.unpack_from(">II", blob, 16 + layer * 8)
                self.assertEqual(offset % 64, 0)
                self.assertEqual(size, 1_131_008)
                self.assertLessEqual(offset + size, len(blob))
                lengths.append(size)
        self.assertEqual(sum(lengths), 6_786_048)
        self.assertEqual(first["x5_resident"][:8], b"T64X5R01")
        self.assertEqual(len(first["prompt_ids"]), 128)


class HeldoutX5VerifierTests(unittest.TestCase):
    reps = 3

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.build = Path(self.tmp.name) / "build"
        self.build.mkdir()
        self.sram = Path(self.tmp.name) / "telemetry.sav"
        self.expected = {
            "schema": "heldout-x5-pingpong-host-oracle-v2", "context": 128,
            "cases": {case: {"token_id": i + 20, "logits_crc32": f"{0x12340000 + i:08x}"}
                      for i, case in enumerate(CASE_IDS)},
        }
        expected_bytes = (json.dumps(self.expected, sort_keys=True, indent=2) + "\n").encode()
        (self.build / "expected.json").write_bytes(expected_bytes)
        prompt_source = b'{"prompts":[{"ids":[1]}]}\n'
        (self.build / "source_prompts.json").write_bytes(prompt_source)
        sources = {"prompts.bin": "a" * 64, "builder.py": "b" * 64}
        fingerprint = sha(json.dumps(sources, sort_keys=True).encode())
        build_id = "t64rom1:x5" + fingerprint[:20]
        rom = bytearray(4096)
        rom[:4] = bytes.fromhex("801f0705")
        rom[0x3B:0x3E] = b"NZL"
        rom[256:256 + len(build_id)] = build_id.encode()
        elf = b"synthetic host fixture ELF"
        (self.build / ROM_BUILD).write_bytes(rom)
        (self.build / ELF_BUILD).write_bytes(elf)
        self.meta = {
            "schema": "tensor64-heldout-x5-pingpong-build-v2",
            "rom_build_id": build_id, "rom_sha256": sha(bytes(rom)),
            "elf_sha256": sha(elf), "rom_bytes": len(rom),
            "expected_sha256": sha(expected_bytes), "source_prompts_sha256": sha(prompt_source),
            "prompts_sha256": sources["prompts.bin"], "source_sha256": sources,
            "source_fingerprint": fingerprint, "x5_pi_bytes_per_token": 6_786_048,
            "traffic_accounting_steps": 128, "context_length": 128, "repetitions_per_case": self.reps,
            "harness": "sol5_full_context_x5_pingpong_v2", "full_context": 128,
            "gemv_overlay": "rsp_gemv_pipeline_cached_wait.S",
            "sol5_profile": {"norm": "fused_rmsnorm_quant", "quant": "standalone_only", "batch_linears": False,
                              "swiglu_execution": "prepared_cpu", "profile_contract": "complete_fused_call",
                              "cached_act_gemv": True},
            "physical_upload_performed": False, "physical_measurement_taken": False,
        }
        self.rows = self._telemetry_rows()
        self._save()

    def _telemetry_rows(self):
        rows = [
            "META,schema=heldout_x5_pingpong_v2",
            "T64BENCH,HELDOUT_X5_DONE,1",
            "STATUS,heldout_x5_pingpong,passed",
            "T64BENCH,X5_PI,lat=5,pwd=5,pgs=15,rls=1",
            "T64BENCH,X5_SD_GEOMETRY,layout=1,first_lba=8192,last_lba=524288,declared_sectors=524289,read_only=1",
            "T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals",
            "T64BENCH,X5_SOL5_PROFILE,library=video_cached_wait_build1,gemv_overlay=scaled_gemv_cached_wait,batch_linears=0,swiglu_execution=prepared_cpu,profile_core=1",
        ]
        for rep, (case_i, case) in ((r, ic) for r in range(self.reps) for ic in enumerate(CASE_IDS)):
            expected = self.expected["cases"][case]
            if True:
                rows.append(f"T64BENCH,E2E_TOK,case={case},rep={rep},i=0,id={expected['token_id']},"
                            f"crc={expected['logits_crc32']},start=100,end=200,ticks=100,compute_ticks=100,ctx=128")
                stage = {name: (100 if name == "gemv" else 0) for name in STAGES}
                rows.append("T64BENCH,E2E_STAGES,case=" + case + f",rep={rep},scope=decode,tokens=1," +
                            ",".join(f"{k}={v}" for k, v in stage.items()))
                rows.append(f"T64BENCH,SOL5_ACCOUNT,case={case},rep={rep},tokens=1,total_ticks=100,stage_ticks=100,unattributed_ticks=0")
                if case != "ctrl_resident":
                    for group in range(2):
                        for pass_id in range(2):
                            for layer in range(3):
                                loaded = int(pass_id == 0)
                                cold = int(pass_id == 0 and layer == 0)
                                rows.append(f"T64BENCH,X5_LAYER_BOUNDARY,case={case},rep={rep},token=127,group={group},pass={pass_id},layer={layer},"
                                            f"cold_group_start={cold},loaded={loaded},reused={1-loaded},pi_transfer_ticks={10 if loaded else 0},wait_ticks={3 if loaded else 0}")
                pi = 0 if case == "ctrl_resident" else 6_786_048 * 128
                sd = 8 * 128 if case == "x5_pingpong_sd8" else 0
                rows.append(f"T64BENCH,X5_CASE_IO,case={case},rep={rep},traffic_steps=128,pi_bytes={pi},pi_window_ticks={1000 if pi else 0},"
                            f"pi_wait_ticks=25,sd_reads={sd},sd_ticks={50 if sd else 0},sd_checksum={case_i:08x},"
                            "rdram_highwater_bytes=6800000,ticks_per_sec=46875000")
        rows.append("T64BENCH,SOL5_VIDEO,hz=1,width=256,height=240,framebuffer_bytes=122880,beats=3,irq_ticks=50")
        rows.append("T64BENCH,X5_FINAL,rdram_highwater_bytes=6800000,heap_peak_used_bytes=1000000,heap_total_bytes=7000000,samples=3,guards=1")
        return rows

    def _save(self):
        (self.build / "manifest.json").write_text(json.dumps(self.meta, sort_keys=True) + "\n")
        payload = ("\n".join(self.rows) + "\n").encode()
        envelope = MAGIC + struct.pack(">6I", len(payload), zlib.crc32(payload) & 0xFFFFFFFF,
                                        DONE, 1, 46_875_000, 0)
        self.sram.write_bytes((envelope + payload).ljust(32768, b"\0"))

    def test_accepts_clean_capture_and_preserves_evidence_label(self):
        report = verify(self.build, self.sram)
        self.assertEqual(report["status"], "accepted_bit_exact")
        self.assertEqual(report["evidence_class"].split(";")[0], "physical-console capture")
        self.assertEqual(report["cases"]["x5_pingpong_sd8"][0]["sd_reads_per_token"], 8)
        self.assertEqual(report["cases"]["x5_pingpong"][0]["pi_bytes_per_token"], 6_786_048)

    def test_rejects_wrong_oracle_crc_even_with_valid_sram_envelope(self):
        self.rows = [row.replace("crc=12340000", "crc=12340001") for row in self.rows]
        self._save()
        with self.assertRaisesRegex(ValueError, "decoded token/logit CRC mismatch"):
            verify(self.build, self.sram)

    def test_rejects_rdram_over_safety_limit(self):
        self.rows = [row.replace("rdram_highwater_bytes=6800000", "rdram_highwater_bytes=7600000")
                     for row in self.rows]
        self._save()
        with self.assertRaisesRegex(ValueError, "RDRAM safety limit"):
            verify(self.build, self.sram)

    def test_rejects_missing_sol5_profile_contract(self):
        self.rows = [row for row in self.rows if not row.startswith("T64BENCH,SOL5_CONTRACT,")]
        self._save()
        with self.assertRaisesRegex(ValueError, "SOL5 numerical/profile contract"):
            verify(self.build, self.sram)

    def test_rejects_missing_streamed_layer_boundary(self):
        self.rows = [row for row in self.rows if not row.startswith(
            "T64BENCH,X5_LAYER_BOUNDARY,case=x5_pingpong,rep=0,token=127,group=0,pass=0,layer=0,")]
        self._save()
        with self.assertRaisesRegex(ValueError, "12 decode layer boundaries"):
            verify(self.build, self.sram)


class HeldoutX5VerifierOneRepTests(HeldoutX5VerifierTests):
    reps = 1

    def test_rejects_capture_with_more_reps_than_manifest(self):
        self.meta["repetitions_per_case"] = 3
        self._save()
        with self.assertRaisesRegex(ValueError, "x 3 repetitions|interleaved"):
            verify(self.build, self.sram)


class HeldoutX5ProgressSourceTests(unittest.TestCase):
    def test_main_has_usb_progress_and_build_time_reps(self):
        main = (ROOT / "benchmarks/n64/heldout_x5_pingpong_v2/main.c").read_text()
        self.assertIn("#define T64_X5_REPS 3", main)
        self.assertIn("rep < T64_X5_REPS", main)
        self.assertIn("phase=start", main)
        self.assertIn("phase=end", main)
        self.assertIn("(i + 1) % 16 == 0", main)
        self.assertNotIn("X5P", main.split("uint32_t t0 = TICKS_READ();")[1].split("uint32_t t1 = TICKS_READ();")[0])
        builder = (ROOT / "scripts/build_heldout_x5_pingpong_v2.py").read_text()
        self.assertIn("#define T64_X5_REPS {a.reps}", builder)

class HeldoutX5NamedFailureSourceTests(unittest.TestCase):
    def test_failure_paths_are_named_and_telemetry_mirrors_error_lines(self):
        main = (ROOT / "benchmarks/n64/heldout_x5_pingpong_v2/main.c").read_text()
        for step in ("stream_group", "prepare_order", "prepare_pending", "prepare_reuse_pending",
                     "prefill_e_step", "core_dir_header", "resident_header", "map_layer_size"):
            self.assertIn(f'X5_STEP_FAIL("{step}"', main)
        self.assertIn("ERROR,X5_STEP,step=%s,", main)
        telemetry = (ROOT / "benchmarks/n64/hardware_telemetry.c").read_text()
        self.assertIn('strncmp(line, "ERROR,", 6)', telemetry)
        self.assertIn('strncmp(line, "STATUS,", 7)', telemetry)
        self.assertIn('debugf("%s", line)', telemetry)


if __name__ == "__main__":
    unittest.main()
