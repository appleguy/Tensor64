"""Synthetic USB parser checks and isolated probe-staging invariants."""
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from codesign.tick_e2e.probe_attn_chunk import parse_probe as probe
from codesign.tick_e2e.probe_attn_chunk import stage_probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.expected = self.base / "expected.txt"
        self.expected.write_text("".join(
            f"{t} {t+1} {t+1000} {t:08x}\n" for t in range(128)))
        self.known = probe.load_expected(self.expected)

    def capture(self, name, noise=0, missing=None):
        path = self.base / name
        lines = []
        for tok in range(128):
            lines.append(
                "T64BENCH,G3_SUSTAINED_TOKEN,"
                f"index={tok},input={tok+1},id={tok+1000},crc={tok:08x},total_ticks=200000,"
                "sd_job_ticks=1000,ticks_per_sec=46875000")
            for kind, mod, n in (("K", 0, 16), ("V", 3, 8)):
                if (tok, kind) == missing:
                    continue
                chunk = (tok + mod) % n
                delta = (500 if kind == "K" else 900) + (3 if kind == "K" else 7) * chunk + noise
                begin = probe.MASK - 7 if tok == 0 else (tok * 20000 + mod * 17) & probe.MASK
                end = (begin + delta) & probe.MASK
                lines.append(
                    f"T64ATTN,SAMPLE,tok={tok},kind={kind},layer={tok%10},"
                    f"head={(tok//10)%8},half={(tok//80)%2},chunk={chunk},"
                    f"begin={begin},end={end},delta={delta},clock=dp24")
        lines.append("T64BENCH,G3_SUSTAINED_DONE,tokens=128")
        path.write_text("\n".join(lines) + "\n")
        return path

    def test_affine_heldout_and_preserve_historical_arms(self):
        tr = self.capture("train.log")
        ho = self.capture("holdout.log", noise=2)
        candidate = probe.calibrate(tr, ho, dp_hz=62500000, expected=self.known)
        self.assertTrue(candidate["train_t75_exact"])
        self.assertTrue(candidate["heldout_t75_exact"])
        self.assertAlmostEqual(candidate["arms"]["K"]["affine_fit"]["intercept_dp_clocks"], 500)
        self.assertAlmostEqual(candidate["arms"]["K"]["affine_fit"]["slope_dp_clocks_per_chunk_index"], 3)
        self.assertAlmostEqual(candidate["arms"]["K"]["heldout"]["mae_dp_clocks"], 2)
        self.assertAlmostEqual(candidate["arms"]["V"]["affine_fit"]["intercept_dp_clocks"], 900)
        self.assertEqual(candidate["scheduled_token_counts"]["K"], 5120)
        out = self.base / "attention_service_calibration.json"
        out.write_text('{"arms":{"ka_vector_load":{"ticks_per_iteration":8}}}\n')
        probe.merge_calibration(out, candidate)
        updated = json.loads(out.read_text())
        self.assertEqual(updated["arms"]["ka_vector_load"]["ticks_per_iteration"], 8)
        self.assertIn("rsp_attention_chunk_in_situ", updated)

    def test_usb_samples_and_sram_t75_are_separate(self):
        tr = self.capture('train.log')
        telemetry = self.base / 'telemetry.txt'
        parts = tr.read_text().splitlines()
        tr.write_text('\n'.join(x for x in parts if x.startswith('T64ATTN,')) + '\n')
        telemetry.write_text('\n'.join(x for x in parts if x.startswith('T64BENCH,')) + '\n')
        parsed = probe.read_attention(tr, self.known, t75_telemetry=telemetry)
        self.assertEqual(len(parsed['samples']), 256)
        self.assertTrue(parsed['t75_verified'])
        with self.assertRaisesRegex(ValueError, 'T75'):
            probe.read_attention(tr, self.known)

    def test_missing_and_duplicate_or_identical_runs_fail(self):
        tr = self.capture("train.log", missing=(40, "V"))
        with self.assertRaisesRegex(ValueError, "missing"):
            probe.read_attention(tr, self.known)
        tr = self.capture("train.log")
        with self.assertRaisesRegex(ValueError, "distinct"):
            probe.calibrate(tr, tr, dp_hz=62500000, expected=self.known)
        ho = self.capture("holdout.log")
        with self.assertRaisesRegex(ValueError, "duplicate training"):
            probe.calibrate(tr, ho, dp_hz=62500000, expected=self.known)
        text = tr.read_text()
        tr.write_text(text + next(x for x in text.splitlines() if x.startswith("T64ATTN,SAMPLE")) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate attention"):
            probe.read_attention(tr, self.known)

    def test_rewrapped_and_reordered_timing_vector_is_not_heldout(self):
        tr = self.capture("train.log")
        ho = self.capture("holdout.log")
        text = ho.read_text().splitlines()
        usb = [line for line in text if line.startswith("T64ATTN,")]
        sram = [line for line in text if line.startswith("T64BENCH,")]
        ho.write_text("\n".join(sram + ["[copy] " + line for line in reversed(usb)]) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicates the training timing vector"):
            probe.calibrate(tr, ho, dp_hz=62500000, expected=self.known)

    def test_reject_shared_sram_and_missing_or_forged_terminal(self):
        tr = self.capture("train.log")
        ho = self.capture("holdout.log", noise=2)
        with self.assertRaisesRegex(ValueError, "duplicate training telemetry"):
            probe.calibrate(tr, ho, dp_hz=62500000, expected=self.known,
                            train_t75=tr, heldout_t75=tr)
        pristine = tr.read_text()
        done = "T64BENCH,G3_SUSTAINED_DONE,tokens=128\n"
        for alternate in ("", done.replace("128", "127"), done + done):
            tr.write_text(pristine.replace(done, alternate))
            with self.assertRaisesRegex(ValueError, "T75"):
                probe.read_attention(tr, self.known)
        with self.assertRaisesRegex(ValueError, "expected T75"):
            probe.calibrate(tr, ho, dp_hz=62500000)

    def test_crc_and_clock_rate_fail_closed(self):
        tr = self.capture("train.log")
        tr.write_text(tr.read_text().replace("id=1000", "id=5555", 1))
        with self.assertRaisesRegex(ValueError, "T75"):
            probe.read_attention(tr, self.known)
        ho = self.capture("holdout.log", noise=1)
        with self.assertRaisesRegex(ValueError, "DP-clock"):
            probe.calibrate(tr, ho, dp_hz=0, expected=self.known)

    def test_clock_bridge_validates_sparse_printout_and_aggregate(self):
        lines = [f"T64CLK,SAMPLE,i={i},dpc_delta=3125000,count_delta=2343750"
                 for i in probe.BRIDGE_PRINTED]
        lines += ["T64CLK,TOTAL,dpc=250000000,count=187500000,dp_hz_x1000=62500000000",
                  "T64PROF,DONE"]
        join = lambda rows: "\n".join(rows) + "\n"
        self.assertEqual(probe.parse_clock_bridge(join(lines))["dp_hz_x1000"], 62_500_000_000)
        for broken in (lines[:-1], lines[1:], lines + [lines[-1]],
                       [line.replace("62500000000", "62500000001") for line in lines],
                       [lines[0].replace("3125000", "4100000"), *lines[1:]],
                       [lines[0].replace("2343750", "0"), *lines[1:]]):
            with self.subTest(broken=broken):
                with self.assertRaisesRegex(ValueError, "clock bridge"):
                    probe.parse_clock_bridge(join(broken))
        fake = self.base / "unknown.z64"
        fake.write_bytes(b"not a bridge ROM")
        with self.assertRaisesRegex(ValueError, "bridge probe ROM"):
            probe.load_clock_bridge(self.base / "does-not-exist", fake)

    def test_fpga_multiunit_tagged_record(self):
        path = self.base / "fpga.log"
        w = [1, 0, 12, 0, 100, 0, 0, 0, 160, 0, 0, 0, 0x4000, 0x1000, 64, 0]
        path.write_text(
            "T64PROF,META,tok=0,unit=akey,status=0,records=1,loss=0,waits=0,failures=0\n"
            "T64PROF,REC,tok=0,unit=akey,0," +
            ",".join(f"{v:04x}" for v in w) + "\n"
            "T64PROF,SUMMARY,armed=1,unarmed=1,unarmed_mean_ticks=46875,"
            "ticks_per_sec=46875000,bitstream=4d450c6e867a\n"
            "T64PROF,DONE\n")
        out = probe.decode_fpga(path)
        self.assertEqual(out["windows"][0]["tok"], 0)
        self.assertEqual(out["windows"][0]["unit"], "akey")
        self.assertEqual(out["windows"][0]["duration_ticks"], 60)
        self.assertTrue(out["windows"][0]["complete_window_set"])
        self.assertAlmostEqual(out["unarmed_mean_ms"], 1)

    def test_rsp_instrumentation_has_no_extended_command_or_dmem_buffer(self):
        repo = Path(__file__).resolve().parents[3]
        original = (repo / "benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S").read_text()
        patched = stage_probe.patch_rsp(original)
        self.assertEqual(patched.count("mfc0 fp,COP0_DP_CLOCK"), 2)
        self.assertEqual(patched.count("mfc0 k0,COP0_DP_CLOCK"), 2)
        self.assertEqual(patched.count("li s4,KW0\n li t0,15"), 2)
        self.assertIn("RSPQ_DefineCommand KeyDot_Run,16", patched)
        self.assertIn("RSPQ_DefineCommand ValueDot_Run,16", patched)
        self.assertEqual(original.count("KV_STATE: .ds.b 0xB00"), 1)
        self.assertEqual(patched.count("KV_STATE: .ds.b 0xB00"), 1)

    def test_rspq_gp_is_preserved_and_clock_free_bisect_keeps_mailbox(self):
        repo = Path(__file__).resolve().parents[3]
        source = (repo / "benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S").read_text()
        fixed = stage_probe.patch_rsp(source)
        stub = stage_probe.patch_rsp(source, stub=True)
        for assembled in (fixed, stub):
            self.assertNotIn("move gp,a3", assembled)
            self.assertNotIn("srl k1,gp,24", assembled)
            self.assertIn("srl k1,a3,24", assembled)
            self.assertEqual(assembled.count("sw a3,4(t7)"), 2)
            self.assertEqual(assembled.count("li s4,KW0\n li t0,15"), 2)
        self.assertEqual(fixed.count("COP0_DP_CLOCK"), 4)
        self.assertNotIn("COP0_DP_CLOCK", stub)
        self.assertEqual(stub.count("move fp,zero"), 2)
        self.assertEqual(stub.count("move k0,zero"), 2)

    def test_fpga_pi_idle_gate_and_hard_record_cap(self):
        repo = Path(__file__).resolve().parents[3]
        source = (repo / "codesign/tick_e2e/probe_attn_chunk/g3_fpga_prof_probe.h").read_text()
        self.assertIn("0xA4600010u & 3u", source)
        self.assertEqual(source.count("if (!g3_fpga_pi_idle())"), 3)
        self.assertIn("r->raw_count > T64PROF_MAX_RECORDS", source)
        self.assertIn("r->count = r->raw_count > T64PROF_MAX_RECORDS ? T64PROF_MAX_RECORDS", source)
        self.assertIn("T64PROF,SKIP", source)

    def test_fpga_skip_is_counted_without_poisoning_valid_records(self):
        path = self.base / "fpga-with-skip.log"
        words = [1, 0, 12, 0, 100, 0, 0, 0, 160, 0, 0, 0, 0x4000, 0x1000, 64, 0]
        path.write_text(
            "T64PROF,SKIP,tok=2,unit=norm,reason=arm_rejected,state=3,raw_records=0,status=0\n"
            "T64PROF,META,tok=0,unit=akey,status=0,records=1,loss=0,waits=0,failures=0\n"
            "T64PROF,REC,tok=0,unit=akey,0," + ",".join(f"{v:04x}" for v in words) + "\n"
            "T64PROF,SUMMARY,armed=1,unarmed=1,skipped=1,unarmed_mean_ticks=46875,"
            "ticks_per_sec=46875000,bitstream=4d450c6e867a\nT64PROF,DONE\n")
        out = probe.decode_fpga(path)
        self.assertEqual(len(out["windows"]), 1)
        self.assertEqual(out["skipped_samples"][0]["reason"], "arm_rejected")
        path.write_text(path.read_text().replace("skipped=1", "skipped=0"))
        with self.assertRaisesRegex(ValueError, "skip/armed summary"):
            probe.decode_fpga(path)

    def test_real_pipelined_attention_has_both_sample_args(self):
        repo = Path(__file__).resolve().parents[3]
        source = (repo / "benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h").read_text()
        changed = stage_probe.patch_attention_pipeline(source)
        self.assertIn("g3_ac_arg(0,l,h,half)", changed)
        self.assertIn("g3_ac_arg(1,l,h,half)", changed)
        self.assertEqual(changed.count("g3_ac_arg("), 2)
        self.assertEqual(source.count("g3_ac_arg("), 0)


if __name__ == "__main__":
    unittest.main()
