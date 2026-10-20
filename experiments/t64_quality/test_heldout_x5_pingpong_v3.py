"""Host-only builder, ring-schedule and strict-verifier tests for held-out X5 3x2 (v3)."""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

from scripts.build_heldout_x5_pingpong_v3 import generate_inputs, patch_core, patch_header
from experiments.t64_quality.verify_heldout_x5_pingpong_capture_v3 import CASE_IDS, STAGES, verify
from scripts.build_sol5_pipeline_v1 import profile_core

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "benchmarks/n64/heldout_x5_pingpong_v3"
MAGIC = b"T64HW02\x00"
DONE = 0x444F4E45
ROM_BUILD = "heldout_x5_pingpong_v3.z64"
ELF_BUILD = "heldout_x5_pingpong_v3.elf"
LAYER_BYTES = 1_131_008
PER_PASS_BYTES = 6 * LAYER_BYTES


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class HeldoutX5BuilderTests(unittest.TestCase):
    def test_grouped_core_transform_is_3x2x2_with_token_end_hook(self):
        h = subprocess.check_output(["git", "show", "8e73370:benchmarks/n64/e2e_decoder_v1/e2e_core.h"], cwd=ROOT, text=True)
        c = subprocess.check_output(["git", "show", "8e73370:benchmarks/n64/e2e_decoder_v1/e2e_core.c"], cwd=ROOT, text=True)
        patched_h, patched_c = patch_header(h), patch_core(profile_core(c))
        self.assertIn("loops_per_group[3]", patched_h)
        self.assertIn("bool (*token_end)(void *ctx, e_model *model);", patched_h)
        self.assertIn("m->n_groups = layers == 6 ? 3 : 1;", patched_c)
        self.assertIn("for (unsigned g = 0; g < m->n_groups; ++g)", patched_c)
        self.assertIn("step_base += m->loops_per_group[g] * layers_per_group", patched_c)
        self.assertIn("be->token_end(be->ctx", patched_c)
        # the hook sits after the group loop and before the position increment / final norm+head
        self.assertLess(patched_c.index("be->token_end"), patched_c.index("s->pos++;"))
        self.assertIn("TICK(s, S_NORM, {", patched_c)

    def test_main_policies_and_cache_contract(self):
        main = (SRC / "main.c").read_text()
        for name in ("ctrl_resident", "x5g3", "x5g3_cr", "x5g3_ring_cr"):
            self.assertIn(f'"{name}"', main)
        self.assertIn("ring_may_issue(&stream.ring", main)
        self.assertIn("ring_pass_start(&s->ring", main)
        self.assertIn("ring_token_end(&s->ring)", main)
        self.assertIn("dma_read_async(dst, im->rom_addr + im->layer_off[l], bytes)", main)
        self.assertIn("image->rom_addr = rom_alias & 0x1fffffffu", main)
        # no per-transfer pre-DMA op in cpu_read_ranges: the only pre-DMA op is guarded by CACHE_FULL
        issue = main.split("static void issue_load")[1].split("static void fence_pending")[0]
        self.assertIn("if (stream.cache == CACHE_FULL)", issue)
        self.assertEqual(issue.count("data_cache_hit_writeback_invalidate"), 1)
        fence = main.split("static void fence_pending")[1].split("static void ring_poll")[0]
        self.assertIn("data_cache_hit_invalidate(dst + stream.cpu_off, bytes - stream.cpu_off)", fence)
        self.assertIn("if (cfg->cache == CACHE_CPU_READ) data_cache_hit_writeback_invalidate(core_buffer", main)
        self.assertEqual(main.count("t64_crash_recovery_install();"), 1)
        self.assertLess(main.index("int main(void) {"), main.index("t64_crash_recovery_install();"))
        self.assertTrue(main.split("int main(void) {")[1].lstrip().startswith("t64_crash_recovery_install();"))
        self.assertNotIn("cart_card", main)
        # boundary records are buffered and printed after t1
        window = main.split("uint32_t t0 = TICKS_READ();")[1].split("uint32_t t1 = TICKS_READ();")[0]
        self.assertNotIn("X5P", window)
        self.assertNotIn("logf", window)
        self.assertLess(main.index("uint32_t t1 = TICKS_READ();"), main.index("log_boundaries(name, rep, traffic_steps);"))

    def test_makefile_links_crash_recovery_and_wraps_assert(self):
        mk = (SRC / "Makefile").read_text()
        self.assertIn("crash_recovery.o", mk)
        self.assertIn("sc64aux.o", mk)
        self.assertIn("--wrap=debug_assert_func_f", mk)
        for suffix in "abc":
            self.assertIn(f"x5g3_core_{suffix}.bin", mk)

    def test_deterministic_inputs_and_group_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / "prompts.json"
            prompts.write_text(json.dumps({"prompts": [{"ids": [1, 2, 3, 4]}]}))
            first = generate_inputs(20261019, prompts)
            second = generate_inputs(20261019, prompts)
        for key in ("control", "x5_full", "x5_resident", "x5_core_a", "x5_core_b", "x5_core_c", "prompts"):
            self.assertEqual(first[key], second[key], key)
        self.assertEqual(struct.unpack_from(">I", first["control"], 8)[0], 50)
        self.assertEqual(struct.unpack_from(">I", first["x5_full"], 8)[0], 92)
        lengths = []
        for blob in (first["x5_core_a"], first["x5_core_b"], first["x5_core_c"]):
            self.assertEqual(blob[:8], b"T64X5G02")
            self.assertEqual(struct.unpack_from(">I", blob, 8)[0], 2)
            for layer in range(2):
                offset, size = struct.unpack_from(">II", blob, 16 + layer * 8)
                self.assertEqual(offset % 64, 0)
                self.assertEqual(size, LAYER_BYTES)
                self.assertLessEqual(offset + size, len(blob))
                lengths.append(size)
        self.assertEqual(sum(lengths), PER_PASS_BYTES)
        self.assertEqual(len(first["prompt_ids"]), 128)

    def test_group_layers_carry_the_same_weights_as_the_b24_six_layer_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / "prompts.json"
            prompts.write_text(json.dumps({"prompts": [{"ids": [1, 2, 3, 4]}]}))
            inp = generate_inputs(20261019, prompts)
        blobs = [inp["x5_core_a"], inp["x5_core_b"], inp["x5_core_c"]]
        # step embeds per (group, loop, layer) sit at the tail of each layer record, indexed g*4 + r*2 + l
        full = inp["x5_full"]
        n = struct.unpack_from(">I", full, 8)[0]
        table = [struct.unpack_from(">II", full, 16 + 8 * i) for i in range(n)]
        step_off, step_len = table[n - 3]   # step_embed is third from last: step_embed, rope_cos, rope_sin
        self.assertEqual(step_len, 12 * 512 * 4)
        for g, blob in enumerate(blobs):
            for l in range(2):
                off, size = struct.unpack_from(">II", blob, 16 + 8 * l)
                rec = blob[off:off + size]
                tail = rec.rstrip(b"\0")
                for r in range(2):
                    idx = g * 4 + r * 2 + l
                    want = full[step_off + idx * 2048: step_off + (idx + 1) * 2048]
                    self.assertIn(want, rec, (g, l, r))


class RingScheduleTests(unittest.TestCase):
    def test_synthetic_ring_schedule_never_reuses_a_slot_early(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_ring_sched"
            subprocess.run([cc, "-O2", "-Wall", "-Werror", "-I", str(SRC), str(SRC / "test_ring_sched.c"), "-o", str(exe)],
                           check=True)
            out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        self.assertIn("ring_sched ok loads=36 max_in_flight=1", out)

    def test_ring_header_slot_rule(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        src = r'''
#include <stdio.h>
#include "x5_ring_sched.h"
int main(void) {
    ring_sched r; ring_init(&r);
    /* loads 0..2 free initially; load 3 (slot 0) needs load 0's last pass (group0 loop1 layer0) finished */
    if (!ring_slot_free(&r, 2) || ring_slot_free(&r, 3)) return 1;
    ring_pass_start(&r, 0, 0, 0, 0); ring_pass_start(&r, 0, 0, 0, 1);
    ring_pass_start(&r, 0, 0, 1, 0);
    if (ring_slot_free(&r, 3)) return 2;          /* first loop pass of L0 done, second still running */
    ring_pass_start(&r, 0, 0, 1, 1);               /* retires group0 loop1 layer0 = last pass of load 0 */
    if (!ring_slot_free(&r, 3) || ring_slot_free(&r, 4)) return 3;
    if (ring_may_issue(&r, 3, 36, true) || ring_may_issue(&r, 36, 36, false) || !ring_may_issue(&r, 3, 36, false)) return 4;
    puts("ok"); return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            c = Path(tmp) / "t.c"; c.write_text(src)
            exe = Path(tmp) / "t"
            subprocess.run([cc, "-Wall", "-Werror", "-I", str(SRC), str(c), "-o", str(exe)], check=True)
            self.assertEqual(subprocess.run([str(exe)], capture_output=True, text=True).stdout.strip(), "ok")


class HeldoutX5VerifierTests(unittest.TestCase):
    reps = 1

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.build = Path(self.tmp.name) / "build"
        self.build.mkdir()
        self.sram = Path(self.tmp.name) / "telemetry.sav"
        self.expected = {
            "schema": "heldout-x5-3x2-host-oracle-v3", "context": 128,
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
            "schema": "tensor64-heldout-x5-3x2-build-v3",
            "rom_build_id": build_id, "rom_sha256": sha(bytes(rom)),
            "elf_sha256": sha(elf), "rom_bytes": len(rom),
            "expected_sha256": sha(expected_bytes), "source_prompts_sha256": sha(prompt_source),
            "prompts_sha256": sources["prompts.bin"], "source_sha256": sources,
            "source_fingerprint": fingerprint, "x5_layer_bytes": LAYER_BYTES, "x5_pi_bytes_per_token": PER_PASS_BYTES,
            "traffic_accounting_steps": 128, "context_length": 128, "repetitions_per_case": self.reps,
            "harness": "sol5_full_context_x5_3x2_v3", "full_context": 128,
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
            "META,schema=heldout_x5_pingpong_v3",
            "T64BENCH,HELDOUT_X5_DONE,1",
            "STATUS,heldout_x5_pingpong,passed",
            "T64BENCH,X5_PI,lat=5,pwd=5,pgs=15,rls=1",
            "T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals",
            "T64BENCH,X5_SOL5_PROFILE,library=video_cached_wait_build1,gemv_overlay=scaled_gemv_cached_wait,batch_linears=0,swiglu_execution=prepared_cpu,profile_core=1",
        ]
        for rep, (case_i, case) in ((r, ic) for r in range(self.reps) for ic in enumerate(CASE_IDS)):
            expected = self.expected["cases"][case]
            rows.append(f"T64BENCH,E2E_TOK,case={case},rep={rep},i=0,id={expected['token_id']},"
                        f"crc={expected['logits_crc32']},start=100,end=200,ticks=100,compute_ticks=100,ctx=128")
            stage = {name: (100 if name == "gemv" else 0) for name in STAGES}
            rows.append("T64BENCH,E2E_STAGES,case=" + case + f",rep={rep},scope=decode,tokens=1," +
                        ",".join(f"{k}={v}" for k, v in stage.items()))
            rows.append(f"T64BENCH,SOL5_ACCOUNT,case={case},rep={rep},tokens=1,total_ticks=100,stage_ticks=100,unattributed_ticks=0")
            streamed = case != "ctrl_resident"
            if streamed:
                for group in range(3):
                    for pass_id in range(2):
                        for layer in range(2):
                            loaded = int(pass_id == 0)
                            cold = int(pass_id == 0 and layer == 0)
                            rows.append(f"T64BENCH,X5_LAYER_BOUNDARY,case={case},rep={rep},token=127,group={group},pass={pass_id},layer={layer},"
                                        f"cold_group_start={cold},loaded={loaded},reused={1-loaded},pi_transfer_ticks={10 if loaded else 0},"
                                        f"wait_ticks={3 if loaded else 0},pre_cache_ticks={5 if loaded and case == 'x5g3' else 0},"
                                        f"post_cache_ticks={2 if loaded else 0},map_ticks={4 if loaded else 0}")
            transfers = 6 * 128 if streamed else 0
            pre = 7 if case == "x5g3" else 0
            polls = 300 if case == "x5g3_ring_cr" else 0
            rows.append(f"T64BENCH,X5_CASE_IO,case={case},rep={rep},traffic_steps=128,transfers={transfers},pi_bytes={transfers * LAYER_BYTES},"
                        f"pi_window_ticks={1000 if streamed else 0},pi_wait_ticks=25,pre_dma_cache_ticks={pre},post_fence_cache_ticks=9,"
                        f"map_ticks=11,polls_issued={polls},max_dma_in_flight={1 if streamed else 0},"
                        "rdram_highwater_bytes=6500000,ticks_per_sec=46875000")
        rows.append("T64BENCH,SOL5_VIDEO,hz=1,width=256,height=240,framebuffer_bytes=122880,beats=3,irq_ticks=50")
        rows.append("T64BENCH,X5_FINAL,rdram_highwater_bytes=6500000,heap_peak_used_bytes=1000000,heap_total_bytes=7000000,samples=3,guards=1")
        return rows

    def _save(self):
        (self.build / "manifest.json").write_text(json.dumps(self.meta, sort_keys=True) + "\n")
        payload = ("\n".join(self.rows) + "\n").encode()
        envelope = MAGIC + struct.pack(">6I", len(payload), zlib.crc32(payload) & 0xFFFFFFFF,
                                        DONE, 1, 46_875_000, 0)
        self.sram.write_bytes((envelope + payload).ljust(32768, b"\0"))

    def _mutate(self, old, new, count=None):
        self.rows = [row.replace(old, new) for row in self.rows]
        self._save()

    def test_accepts_clean_capture_with_all_four_cases(self):
        report = verify(self.build, self.sram)
        self.assertEqual(report["status"], "accepted_bit_exact")
        self.assertEqual(set(report["cases"]), set(CASE_IDS))
        self.assertEqual(report["cases"]["x5g3_ring_cr"][0]["transfers"], 768)
        self.assertEqual(report["cases"]["x5g3_ring_cr"][0]["pi_bytes_per_token"], PER_PASS_BYTES)

    def test_rejects_wrong_oracle_crc(self):
        self._mutate("crc=12340001", "crc=12340009")
        with self.assertRaisesRegex(ValueError, "decoded token/logit CRC mismatch"):
            verify(self.build, self.sram)

    def test_rejects_dma_in_flight_over_one(self):
        self._mutate("max_dma_in_flight=1", "max_dma_in_flight=2")
        with self.assertRaisesRegex(ValueError, "max_dma_in_flight"):
            verify(self.build, self.sram)

    def test_rejects_pi_bytes_not_transfers_times_layer(self):
        self._mutate(f"pi_bytes={768 * LAYER_BYTES}", f"pi_bytes={768 * LAYER_BYTES + 64}")
        with self.assertRaisesRegex(ValueError, "traffic count mismatch"):
            verify(self.build, self.sram)

    def test_rejects_missing_case(self):
        self.rows = [r for r in self.rows if "case=x5g3_ring_cr" not in r]
        self._save()
        with self.assertRaises(ValueError):
            verify(self.build, self.sram)

    def test_rejects_cr_case_with_pre_dma_op(self):
        self.rows = [r.replace("pre_dma_cache_ticks=0", "pre_dma_cache_ticks=3") if "case=x5g3_cr," in r else r
                     for r in self.rows]
        self._save()
        with self.assertRaisesRegex(ValueError, "pre-DMA cache op"):
            verify(self.build, self.sram)

    def test_rejects_rdram_over_b24_guard(self):
        self._mutate("rdram_highwater_bytes=6500000", "rdram_highwater_bytes=6700000")
        with self.assertRaisesRegex(ValueError, "RDRAM guard"):
            verify(self.build, self.sram)

    def test_rejects_missing_streamed_layer_boundary(self):
        self.rows = [row for row in self.rows if not row.startswith(
            "T64BENCH,X5_LAYER_BOUNDARY,case=x5g3,rep=0,token=127,group=0,pass=0,layer=0,")]
        self._save()
        with self.assertRaisesRegex(ValueError, "12 decode layer boundaries"):
            verify(self.build, self.sram)

    def test_rejects_truncated_log(self):
        self.rows.append("T64HW,TRUNCATED,1")
        self._save()
        with self.assertRaisesRegex(ValueError, "truncated"):
            verify(self.build, self.sram)


if __name__ == "__main__":
    unittest.main()
