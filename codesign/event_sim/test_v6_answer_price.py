"""Nested wall and SD-read attribution on synthetic native V8 captures."""
import unittest

from scripts.test_tinybrain_answer import receipt, fast_receipt
from scripts.tinybrain_answer_log import verify, verify_fast
from .v6_answer_price import calibration, compare
from .v6_answer_report import render
from .v6_stream_price import HZ, PINS, score


def panel(*args, fast=False, **kwargs):
    target = "tinybrain-answer-fast" if fast else "tinybrain-answer"
    decode, sample = (verify_fast, fast_receipt) if fast else (verify, receipt)
    return dict(target=target, state=target, status="complete", evidence="physical-capture",
                readback_verified=True, sram_before="a", sram_after="a", rom_zhash=PINS[target],
                result=decode(sample(*args, **kwargs)))


class NativeAnswer(unittest.TestCase):
    def test_phases_close_after_wrap(self):
        data = score(panel())
        m = data["metrics"]
        self.assertEqual(m["prompt_to_first_id_s"], (2**33+17)/HZ)
        self.assertEqual(m["read_bytes"], (350000+27+3+32)*512)
        self.assertEqual(m["read_s"], (2**32+6+39+12+80)/HZ)
        self.assertEqual(m["read_calls"], 2016)
        self.assertEqual((m["natural_stop"], m["later_decisions"]), (1,3))
        self.assertEqual(m["terminal_decision_s"], 17/HZ)
        self.assertEqual(data["choices"][-1]["piece"]["ticks"], 0)
        self.assertEqual(data["choices"][0]["decision"]["ticks"], 2**33+17)
        for p in data["phases"].values():
            self.assertEqual(p["read_ticks"]+p["other_ticks"],p["ticks"])
        self.assertEqual(data["total_ticks"],sum(p["ticks"] for p in data["phases"].values())
                         +m["outer_gap_ticks"]+m["inference_gap_ticks"])

    def test_untaught_and_cap(self):
        one = score(panel((1,), (b"",)))["metrics"]
        self.assertEqual((one["matching_ids"], one["later_decisions"],one["natural_stop"]), (0,0,1))
        censored = score(panel((23,)*105, (b"x",)*105, reason="cap"))["metrics"]
        self.assertEqual((censored["positions"],censored["natural_stop"]), (128,0))

    def test_reject_nonphysical_and_misaccounted(self):
        off = panel(mode="host")
        bad = panel()
        bad["result"]["phases"]["prefill"]["sd"] += 1
        wrong = panel()
        wrong["rom_zhash"] = PINS["v6-qkv-context"]
        for case in (off, bad, wrong):
            with self.assertRaises(ValueError):
                score(case)


class FastAnswer(unittest.TestCase):
    def test_report_keeps_nested_intervals_and_unassigned_gaps(self):
        data = compare(panel(), panel(fast=True))
        for run in (data["stock"], data["fast"]):
            low, high = run["choices"][0]["from_mount_to_id_s"]
            self.assertEqual(low, (11+101+2**33+17)/HZ)
            self.assertEqual(high, (11+101+2**33+17+7)/HZ)
            self.assertEqual(run["choices"][-1]["from_mount_to_id_s"][1],
                             (run["total_ticks"]-13)/HZ)
            self.assertEqual(run["metrics"]["model_read_calls"], 2016)
        self.assertEqual(data["metrics"]["total_saved_s"], 0)
        self.assertEqual(data["metrics"]["outside_read_saved_s"], 6/HZ)
        self.assertEqual(data["metrics"]["read_saved_s"], -6/HZ)
        self.assertEqual(data["metrics"]["model_read_saved_s"], 0)
        self.assertIn("Decode 3", render(data))
        mismatch = compare(panel(), panel((7,), (b"",), fast=True))
        self.assertIn("unmatched history", render(mismatch))
        self.assertIn("unavailable", render(mismatch))

    def test_projection_checks_stage_traffic_and_fast_use(self):
        pair = compare(panel(), panel(fast=True))
        arms = pair["fast"]["reads"]["fast"]
        policy = {"direct": dict(path_calls={}, path_sectors={}, seconds=1),
                  "guest_316": dict(path_calls={"fast":arms["calls"]},
                                    path_sectors={"fast":arms["sectors"]}, seconds=0.5)}
        def group(calls, sectors):
            return dict(calls=calls, sectors=sectors, policy=policy)
        groups = dict(init=group(3,32), prefill=group(2001,350000), all=group(2016,350062))
        for i in range(3):
            groups[f"decode{i+1}"] = group(3,9)
            groups[f"piece{i}"] = group(1,1)
        p = dict(hz=HZ, prompt="b18", primary="guest_316", groups=groups)
        pair["calibration"] = calibration(pair, p)
        self.assertTrue(pair["calibration"]["eligible"])
        self.assertIn("measured minus projected", render(pair))
        groups["decode1"]["sectors"] += 1
        groups["decode2"]["sectors"] -= 1
        self.assertFalse(calibration(pair, p)["eligible"])
        self.assertFalse(calibration(compare(panel(), panel(fast=True,available=False)), p)["eligible"])

    def test_two_views_of_same_reads(self):
        out = score(panel(fast=True))
        self.assertTrue(out["fast_used"] and out["fast_timing_usable"] and out["completed_sd_answer"])
        self.assertEqual(out["handback"], dict(release=0,reopen=0,restored=1,
                         fast=dict(available=1, restored=1, error=0, denied=0)))
        n, f = out["reads"]["native"], out["reads"]["fast"]
        self.assertEqual((n["calls"], n["bytes"], n["read_ticks"]), (10, 23*512, 62))
        self.assertEqual((f["calls"], f["bytes"], f["read_ticks"]), (2007, 350040*512, 2**32+81))
        for k in ("calls", "bytes", "sectors", "read_ticks"):
            self.assertEqual(n[k]+f[k], sum(q[k] for q in out["phases"].values()))
        self.assertEqual(out["metrics"]["read_ticks"], 2**32+143)
        self.assertEqual(out["choices"][-1]["piece"]["ticks"], 0)
        self.assertEqual(out["metrics"]["prompt_to_first_id_s"], (2**33+17)/HZ)
        self.assertEqual(out["metrics"]["first_piece_s"], 8/HZ)

    def test_pair_does_not_require_archived_path(self):
        args = ((0,1234,1), (b"\0",b"\xff",b""))
        a, b = panel(*args), panel(*args, fast=True)
        # Shift a raw decision clock plus enclosing clocks to check the sign.
        rows = fast_receipt(*args)
        for i, line in enumerate(rows):
            if line.startswith("TBAF,TOKEN,i=1,"):
                rows[i] = line.replace("ticks=17,", "ticks=20,")
            elif line.startswith("TBAF,PHASE,name=decode,"):
                rows[i] = line.replace("ticks=34,", "ticks=37,")
        for k in ("total","infer"):
            before = b["result"]["end"][k]
            rows[-1] = rows[-1].replace(f"{k}={before}", f"{k}={before+3}")
        b["result"] = verify_fast(rows)
        out = compare(a,b)
        self.assertTrue(out["matched_fast_path"])
        self.assertFalse(out["fast"]["reference"]["ids_equal"])
        self.assertEqual(out["metrics"]["equal_prefix"], 3)
        self.assertEqual(out["metrics"]["infer_delta_ticks"], -3)
        self.assertEqual(out["metrics"]["total_delta_ticks"], -3)
        self.assertEqual(out["decisions"][1]["decision"]["ticks"], -3)
        self.assertEqual(out["phase_deltas"]["prefill"]["ticks"], 0)
        self.assertEqual(out["phase_deltas"]["mount"]["read_ticks"], -6)

    def test_first_difference_has_common_history(self):
        b = panel((31928,21660,25,7),fast=True)
        out = compare(panel(), b)
        self.assertFalse(out["matched_fast_path"])
        self.assertEqual(out["first_different_id"], 1)
        self.assertEqual(out["metrics"]["same_bytes"], 1)
        self.assertEqual(out["metrics"]["common_input_decisions"], 2)
        self.assertIsNotNone(out["decisions"][1]["decision"])
        self.assertIsNone(out["decisions"][1]["piece"])
        self.assertIsNone(out["decisions"][2]["decision"])
        self.assertNotIn("total_delta_ticks", out["metrics"])
        self.assertEqual(list(out["phase_deltas"]), ["prefill"])
        different_bytes = compare(panel(), panel(pieces=(b"B",b" hive",b"\n",b""),fast=True))
        self.assertIsNone(different_bytes["first_different_id"])
        self.assertFalse(different_bytes["matched_fast_path"])
        self.assertTrue(different_bytes["decisions"][2]["same_input"])

    def test_cap_and_unavailable(self):
        args = ((25,)*105, (b"x",)*105)
        a, b = panel(*args, reason="cap"), panel(*args, reason="cap", fast=True)
        out = compare(a,b)
        self.assertEqual((out["fast"]["metrics"]["cap"], out["metrics"]["both_stopped"]), (1, 0))
        self.assertFalse(out["fast"]["completed_sd_answer"])
        self.assertEqual(out["metrics"]["common_input_decisions"], 105)
        immediate = score(panel((7,), (b"",), fast=True))
        self.assertTrue(immediate["completed_sd_answer"])
        self.assertEqual(immediate["metrics"]["later_decisions"], 0)
        out = compare(panel(),panel(fast=True, available=False))
        self.assertTrue(out["fast"]["completed_sd_answer"])
        self.assertFalse(out["fast"]["fast_timing_usable"])
        self.assertFalse(out["matched_fast_path"])
        self.assertNotIn("total_delta_ticks", out["metrics"])

    def test_reject_fallback_cross_pin_and_corrupt_meters(self):
        with self.assertRaises(ValueError):
            score(panel((), (), mode="unsupported", reason="mount", fast=True))
        with self.assertRaises(ValueError):
            compare(panel(fast=True),panel())
        mutations = (lambda r:r["result"]["fast"].update(restored=0),
                     lambda r:r["result"]["fast"].update(denied=1),
                     lambda r:r["result"]["end"].update(reopen=-1),
                     lambda r:r["result"].update(terminal="TBAF,END,mode=unsupported"),
                     lambda r:r["result"]["reads"]["fast"].update(sd=10),
                     lambda r:r["result"]["reads"]["native"].update(sectors=20),
                     lambda r:r["result"]["reads"]["fast"].update(calls=2000),
                     lambda r:r["result"]["prompt"]["ids"].pop(),
                     lambda r:r.update(result=panel()["result"]),
                     lambda r:r.update(rom_zhash=PINS["tinybrain-answer"]))
        for change in mutations:
            b = panel(fast=True)
            change(b)
            with self.assertRaises(ValueError):
                score(b)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.282
# FAST · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.327
