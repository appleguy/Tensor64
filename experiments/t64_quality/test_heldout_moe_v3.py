"""Host-only builder, slot/routing and strict-verifier checks for held-out MoE v3."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

from scripts import build_heldout_moe_v3 as builder
from experiments.t64_quality import verify_heldout_moe_v3 as verifier
from scripts.verify_grouped_stream_physical import DONE, MAGIC, read_crc_checked_payload

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("T64_HELDOUT_MOE_V3_BUILD", "/nonexistent"))
OWN = ROOT / "benchmarks/n64/heldout_moe_v3"
HZ = 46_875_000


class BankAndRouterTests(unittest.TestCase):
    def test_bank_sizes_and_layout_for_both_families(self):
        self.assertEqual(builder.bank_bytes(256), 208_896)
        self.assertEqual(builder.bank_bytes(768), 626_688)
        self.assertEqual(builder.bank_bytes(512), 417_792)   # the v2.3 bank, same layout rule
        for f_e in (256, 768):
            a = builder.expert_bank(0xC100, f_e)
            self.assertEqual(len(a), builder.bank_bytes(f_e))
            self.assertEqual(a, builder.expert_bank(0xC100, f_e))
            self.assertNotEqual(a, builder.expert_bank(0xC101, f_e))
            off = 0
            for rows, cols in ((f_e, 512), (f_e, 512), (512, f_e)):
                codes, scales = rows * cols // 2, rows * cols // 32
                tile = a[off + codes: off + codes + rows * cols // 256]
                self.assertEqual(a[off + codes: off + codes + scales], tile * 8)
                off += codes + scales
            self.assertEqual(off, len(a))

    def test_router_blob_is_three_layers_of_eight_signed_int8_rows(self):
        router = builder.router_blob(0xC0FFEE)
        self.assertEqual(len(router), 3 * 8 * 512)
        self.assertTrue(all(-4 <= (x if x < 128 else x - 256) <= 4 for x in router))

    def test_expected_header_covers_reps_prompts_and_gen(self):
        rows = [{"case": c, "prompt": str(p), "gen": str(j), "id": "1", "vector_crc": "00000001", "logit_crc": "00000002"}
                for c in builder.CASES for p in range(5) for j in range(6)]
        header = builder.make_expected_header(rows, 2, 1, 6, 123).decode()
        for text in ("#define T64_MOE_REPS 1", "#define T64_MOE_PROMPTS 2", "#define T64_MOE_GEN 6",
                     "#define T64_MOE_PROMPT_LEN 123", "heldout_expected[4][1][2][6]"):
            self.assertIn(text, header)

    def test_context_budget_prompt_plus_gen_fits_128(self):
        for gen in (3, 6, 16):
            self.assertLessEqual((129 - gen) - 1 + gen, 128)


class Top2RoutingAndSlotTests(unittest.TestCase):
    def test_top2_routing_slot_assignment_and_single_dma_in_flight(self):
        with tempfile.TemporaryDirectory(prefix="moe-v3-slot-test-") as temp:
            temp = Path(temp)
            src = temp / "core"
            src.mkdir()
            core_h = builder.core_header(builder.git_bytes("8e73370", builder.CORE + "e2e_core.h"))
            core_c = builder.core_source(builder.git_bytes("8e73370", builder.CORE + "e2e_core.c"))
            (src / "e2e_core.h").write_bytes(core_h)
            (src / "e2e_core.c").write_bytes(core_c)
            for name in ("t64_kernels.h",):
                (src / name).write_bytes(builder.git_bytes("8e73370", builder.KERNEL + name))
            kernels = temp / "kernels"
            kernels.mkdir()
            for name in ("t64_kernels.h", "gemv_i4.c", "norm_quant.c", "swiglu.c", "rope.c", "attn_gqa.c", "head_argmax.c", "kv_store.c", "utils.c"):
                (kernels / name).write_bytes(builder.git_bytes("8e73370", builder.KERNEL + name))
            exe = temp / "slot_test"
            # moe_contract.c includes ../kernels/t64_kernels.h relative to its own directory, so stage it beside a kernels dir.
            own = temp / "heldout_moe_v3"
            own.mkdir()
            for name in ("moe_contract.c", "moe_contract.h", "slot_test.c"):
                (own / name).write_bytes((OWN / name).read_bytes())
            cmd = ["clang", "-std=c17", "-O2", "-ffp-contract=off", f"-I{src}", f"-I{own}", str(src / "e2e_core.c"),
                   str(own / "moe_contract.c"), str(own / "slot_test.c"), "-lm", "-o", str(exe)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            done = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("slot_test OK", done.stdout)


class SourceContractTests(unittest.TestCase):
    def setUp(self):
        self.main = (OWN / "main.c").read_text()
        self.contract = (OWN / "moe_contract.c").read_text()

    def test_timed_window_has_no_progress_or_telemetry_output(self):
        run_case = self.main.split("static int run_case(")[1].split("int main(void)")[0]
        timed = run_case.split("uint32_t start=ticks();")[1].split("/* Per-token instrumentation was buffered")[0]
        self.assertNotIn("MOEP", timed.replace("HM_ORACLE", ""))
        self.assertNotIn("moe_progress", timed)
        self.assertNotIn("HM_TOKEN", timed)
        self.assertIn("HM_TOKEN", run_case.split("/* Per-token instrumentation was buffered")[1])

    def test_cheap_case_has_no_per_fetch_cache_ops(self):
        self.assertIn("cc->cheap?NULL:moe_pre_cache,cc->cheap?NULL:moe_post_cache", self.main)
        self.assertIn("if(cc->cheap)for(unsigned l=0;l<3;l++)for(unsigned k=0;k<cc->top_k;k++)data_cache_hit_writeback_invalidate(moe.slots[l][k],slot_size);", self.main)
        issue = self.main.split("static void moe_issue(")[1].split("static void moe_wait(")[0]
        self.assertNotIn("data_cache", issue)
        self.assertIn("if(m->io.pre_cache) m->io.pre_cache", self.contract)
        self.assertIn("if(io&&io->post_cache) io->post_cache", self.contract)

    def test_expert_slot_memory_is_only_read_by_the_rsp(self):
        # CPU-read audit: expert matrices only reach the backend GEMV (RSP DMA); no CPU code path indexes codes/scales.
        self.assertNotIn("e_code(", self.contract)
        self.assertNotIn("t64_gemv_i4_q6", self.contract)
        self.assertNotIn("->codes[", self.contract)
        self.assertNotIn("->scales[", self.contract)
        self.assertIn("phys24(m->codes)", self.main)
        self.assertIn("phys24(m->scales)", self.main)

    def test_boot_sd_init_failfast_names_and_crash_recovery(self):
        for name in ("ERROR,sd_cart_init", "ERROR,sd_card_init", "ERROR,sd_geometry,lba0_read", "ERROR,sd_geometry,range_not_covered",
                     "ERROR,run_case", "ERROR,slot_alloc", "ERROR,bank_asset"):
            self.assertIn(name, self.main)
        self.assertLess(self.main.index("if(!sd_geometry_check())goto failed;"), self.main.index("for(unsigned rep=0;rep<T64_MOE_REPS"))
        self.assertTrue(self.main.split("int main(void){")[1].lstrip().startswith("t64_crash_recovery_install();"))
        self.assertNotIn("cart_card_rd_dram(sd_buffer", self.main)

    def test_builder_uses_cached_wait_overlay_link_order_and_alias_check(self):
        b = (ROOT / "scripts/build_heldout_moe_v3.py").read_text()
        self.assertIn("rsp_gemv_pipeline_cached_wait.S", b)
        self.assertIn("OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o $(BUILD_DIR)/moe_contract.o", b)
        self.assertIn("--pair','attention:lrintf'", b)
        self.assertIn("audit_icache_hotset.py", b)


def _pack_sram(text: str) -> bytes:
    payload = text.encode()
    image = bytearray(32768)
    image[:8] = MAGIC
    image[8:32] = struct.pack(">6I", len(payload), zlib.crc32(payload) & 0xFFFFFFFF, DONE, 1, HZ, 0)
    image[32:32 + len(payload)] = payload
    return bytes(image)


def synthetic_capture(build: Path) -> list[str]:
    """Telemetry that a correct v3 guest would print, from the host oracle and plausible tick counts."""
    meta = json.loads((build / "manifest.json").read_text())
    expected = json.loads((build / "expected.json").read_text())
    reps, prompts, gen = meta["repetitions_per_case"], meta["prompt_count"], meta["generated_tokens"]
    by_key = {(r["case"], int(r["prompt"]), int(r["gen"])): r for r in expected["results"]}
    prompt_ids = verifier._prompt_sequences(build, gen)
    lines = ["META,schema=heldout_moe_v3", "META,rom_build_id=" + meta["rom_build_id"],
             f"T64BENCH,START,rdram_bytes=8388608,ticks_per_sec={HZ}", "T64BENCH,PI_DOM1,lat=5,pwd=5,pgs=15,rls=1,status=0",
             "T64BENCH,HELDOUT_SD_GEOMETRY,read_only=1,sector_bytes=512,lba_min=8192,lba_max=524288,layout=1,partition_first=2048,partition_last=999999,declared_sectors=1000000"]
    tok_sums = {}
    for rep in range(reps):
        for p in range(prompts):
            for cid, case in enumerate(verifier.CASES):
                spec = verifier.CASE_SPEC[case]
                for g in range(gen):
                    r = by_key[(case, p, g)]
                    token = prompt_ids[p][-1] if g == 0 else int(by_key[(case, p, g - 1)]["id"])
                    lines.append(f"T64BENCH,HM_ORACLE,{rep},{p},{cid},{g},{token},{r['id']},{int(r['vector_crc'], 16):08x},{int(r['logit_crc'], 16):08x},"
                                 f"{r['r0']},{r['r1']},{r['r2']},{r['s0']},{r['s1']},{r['s2']},{r['reuse']}")
                if cid == 0:
                    continue
                for g in range(gen):
                    issues = 1 if g + 1 < gen else 0
                    cheap = spec["cheap_cache"]
                    fence, pif, pre, post = 1000 + g, 500_000 + g, 0 if cheap else 7000, 0 if cheap else 6000
                    fetches = issues * 3 * spec["top_k"]
                    row = dict(fence=fence, pi_fence=pif, pre=pre if issues else 0, post=post, router=2000 * issues, fetches=fetches)
                    lines.append(f"T64BENCH,HM_TOKEN,{rep},{p},{cid},{g},0,{issues},{row['fence']},{row['pi_fence']},{row['pre']},{row['post']},{row['router']},{fetches}")
                    acc = tok_sums.setdefault((rep, case), dict(fence=0, pi_fence=0, pre=0, post=0, router=0))
                    for k in acc:
                        acc[k] += row[k]
    for rep in range(reps):
        for cid, case in enumerate(verifier.CASES):
            spec = verifier.CASE_SPEC[case]
            tokens = prompts * gen
            total = tokens * 20_000_000
            moe = cid != 0
            fetches = tokens * 3 * spec["top_k"]
            sums = tok_sums.get((rep, case), dict(fence=0, pi_fence=0, pre=0, post=0, router=0))
            pi_bytes = fetches * spec["bank_bytes"]
            pi_ticks = 900_000 * tokens if moe else 0
            mbs = pi_bytes * HZ / (pi_ticks * 1e6) if pi_ticks else 0.0
            fields = [f"case={case}", f"case_id={cid}", f"rep={rep}", f"tokens={tokens}", f"total_ticks={total}", f"ms_per_token={total * 1000.0 / (tokens * HZ):.6f}",
                      f"router_ticks={sums['router'] if moe else 0}", f"expert_fetches={fetches}", f"pi_bytes={pi_bytes}", f"pi_ticks={pi_ticks}", f"pi_mb_s={mbs:.6f}",
                      f"pi_wait_ticks={1000 * tokens if moe else 0}", "sd_reads=0", "sd_ticks=0", "sd_checksum=00000000", "reuse_saved=0", "rdram_highwater_bytes=6500000",
                      f"top_k={spec['top_k']}", f"slot_bytes={spec['bank_bytes']}", f"max_dma_in_flight={1 if moe else 0}", f"fence_ticks={sums['fence']}",
                      f"pi_fence_ticks={sums['pi_fence']}", f"pre_cache_ticks={sums['pre']}", f"post_cache_ticks={sums['post']}"]
            fields += [f"{n}={1000 * (i + 1)}" for i, n in enumerate(verifier.STAGES)]
            fields += [f"{n}={5000 + i}" for i, n in enumerate(("shared_norm", "shared_quant", "shared_gemv", "shared_epilogue", "shared_act",
                                                              "expert_norm", "expert_quant", "expert_gemv", "expert_epilogue", "expert_act"))]
            lines.append("T64BENCH,HELDOUT_MOE_SUMMARY," + ",".join(fields))
    lines += ["T64BENCH,HELDOUT_HEAP,rdram_accounted_highwater_bytes=6600000,heap_peak_used_bytes=6000000,heap_total_bytes=7000000",
              "T64BENCH,HELDOUT_MOE_DONE,guard=1,sd_case=0", "STATUS,heldout_moe_v3,passed"]
    return lines


@unittest.skipUnless(BUILD.is_dir(), "set T64_HELDOUT_MOE_V3_BUILD to the private ROM build directory")
class BuiltRomTests(unittest.TestCase):
    def test_built_rom_manifest_and_ranges_validate(self):
        report = verifier.validate_build(BUILD)
        self.assertEqual(report["status"], "valid_build_only")
        self.assertEqual(report["expert_bank_count"], 48)
        self.assertLess(report["rom_bytes"], report["cart_limit_bytes"])

    def test_manifest_counts_match_oracle_rows_and_header(self):
        meta = json.loads((BUILD / "manifest.json").read_text())
        expected = json.loads((BUILD / "expected.json").read_text())
        reps, prompts, gen = verifier._counts(meta)
        self.assertEqual(len(expected["results"]), 4 * prompts * gen)
        self.assertEqual(meta["prompt_tokens"] + meta["generated_tokens"], 129)
        header = (BUILD / "source/benchmarks/n64/e2e_decoder_v1/heldout_expected.h").read_text()
        for define in (f"T64_MOE_REPS {reps}", f"T64_MOE_PROMPTS {prompts}", f"T64_MOE_GEN {gen}"):
            self.assertIn("#define " + define, header)

    def test_oracle_fetch_plan_and_distinct_top2(self):
        expected = json.loads((BUILD / "expected.json").read_text())
        for r in expected["results"]:
            if r["case"] in ("t2_moe8", "t2_moe8_cr"):
                self.assertTrue(all(r[f"r{i}"] != r[f"s{i}"] for i in range(3)))
            if r["case"] == "x3w_moe8":
                self.assertEqual((r["s0"], r["s1"], r["s2"]), ("0", "0", "0"))
        # cheap-cache is arithmetically identical to the per-fetch-maintenance case
        rows = {(r["case"], r["prompt"], r["gen"]): r for r in expected["results"]}
        for (case, p, g), r in rows.items():
            if case == "t2_moe8_cr":
                self.assertEqual(r["vector_crc"], rows[("t2_moe8", p, g)]["vector_crc"])

    def test_staged_stage_names_match_verifier(self):
        import re
        core = (BUILD / "source/benchmarks/n64/e2e_decoder_v1/e2e_core.c").read_text()
        body = re.search(r"e_stage_names\[S_NSTAGE\]\s*=\s*\{(.*?)\};", core, re.S).group(1)
        self.assertEqual(tuple(re.findall(r'"([a-z_]+)"', body)), verifier.STAGES)

    def test_staged_telemetry_and_crash_recovery_are_live_versions(self):
        for name in ("hardware_telemetry.c", "hardware_telemetry.h", "sc64aux.c", "sc64aux.h", "crash_recovery.c", "crash_recovery.h"):
            self.assertEqual((BUILD / "source/benchmarks/n64" / name).read_bytes(), (ROOT / "benchmarks/n64" / name).read_bytes(), name)

    def test_strict_verifier_rejects_noncapture_input(self):
        with tempfile.TemporaryDirectory(prefix="heldout-moe-v3-test-") as temp:
            bad = Path(temp) / "empty.sav"
            bad.write_bytes(bytes(32_768))
            with self.assertRaises(ValueError):
                verifier.verify(BUILD, bad)
        with self.assertRaises(ValueError):
            read_crc_checked_payload(b"short")

    def _verify(self, lines):
        with tempfile.TemporaryDirectory(prefix="heldout-moe-v3-synth-") as temp:
            sav = Path(temp) / "telemetry.sav"
            sav.write_bytes(_pack_sram("\n".join(lines) + "\n"))
            return verifier.verify(BUILD, sav)

    def test_synthetic_capture_is_accepted_and_reports_means(self):
        report = self._verify(synthetic_capture(BUILD))
        self.assertEqual(report["status"], "accepted_bit_exact")
        t2 = report["cases"]["t2_moe8"][0]
        self.assertEqual(t2["expert_fetches"], t2["decoded_tokens"] * 6)
        self.assertEqual(t2["pi_bytes_per_token"], 6 * 208_896)
        self.assertEqual(report["cases"]["x3w_moe8"][0]["pi_bytes_per_token"], 3 * 626_688)
        self.assertEqual(report["cases"]["t2_moe8_cr"][0]["per_token_means_all_decoded_tokens"]["pre_ticks_mean"], 0)
        self.assertEqual(t2["per_token_means_all_decoded_tokens"]["tokens"], t2["decoded_tokens"])
        self.assertIn("per_token_means_prefetched_tokens_only", t2)

    def _mutated(self, predicate, edit):
        lines = synthetic_capture(BUILD)
        for i, line in enumerate(lines):
            if predicate(line):
                lines[i] = edit(line)
                break
        else:
            self.fail("no line matched")
        with self.assertRaises(ValueError):
            self._verify(lines)

    def test_verifier_rejects_wrong_fetch_count_two_in_flight_cache_and_oracle_drift(self):
        # per-token fetch count off plan (top-2 case)
        self._mutated(lambda l: l.startswith("T64BENCH,HM_TOKEN,0,0,1,0,"), lambda l: l.rsplit(",", 1)[0] + ",5")
        # two DMAs in flight
        self._mutated(lambda l: "HELDOUT_MOE_SUMMARY" in l and "case=t2_moe8," in l, lambda l: l.replace("max_dma_in_flight=1", "max_dma_in_flight=2"))
        # cheap-cache case performing per-fetch cache ops (pre-DMA op ticks > 0)
        self._mutated(lambda l: l.startswith("T64BENCH,HM_TOKEN,0,0,2,0,"), lambda l: ",".join(l.split(",")[:10] + ["9"] + l.split(",")[11:]))
        # decoded id drift
        def drift(line):
            head, fields = "T64BENCH,HM_ORACLE,", line.removeprefix("T64BENCH,HM_ORACLE,").split(",")
            fields[5] = str(int(fields[5]) + 1)
            return head + ",".join(fields)
        self._mutated(lambda l: l.startswith("T64BENCH,HM_ORACLE,0,0,3,1,"), drift)
        # a top-2 pick drift (router)
        self._mutated(lambda l: l.startswith("T64BENCH,HM_ORACLE,0,0,1,0,"), lambda l: l.rsplit(",", 7)[0] + ",7,7,7,7,7,7,0")


if __name__ == "__main__":
    unittest.main()
