"""Exercise split PI hits and misses, unsplit sweeps and Count rollover."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-split-checkpoint"


def receipt(physical=True):
    lines, emit = packet("V6CP")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    order = "scsccscsscuu"
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6splitcp1", memory=8388608, schema=1, cases=12)
    emit("PLAN", arms=order, rows=64, cols=512, tiles=16, cut=32, high=14336, low=12544,
         cart_high="0x100a0000", cart_low="0x1009cf00", dram="0x00600040")
    emit("PREP", repack_act=470, imem=80)
    for i, arm in enumerate(order):
        def tick(x):
            # Case 1 probes across rollover, with a valid probe_hi of zero.
            return ((i-1)*1000-145+x) % 2**32

        hit = i in (1, 3)
        probe = {1: 0, 3: 8, 4: 3, 6: 1, 9: 2}.get(i, 0)
        split = arm != "u"
        resume = 185 if hit else 150 if arm == "c" else 140
        done = resume+100 if split else 230
        high_join = 150 if hit else done+20
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=500, ok=1)
        emit("CASE", id=i, arm=arm, warm=int(i >= 2), hit=int(hit), total=340)
        emit("STAMP", id=i, start=tick(0), work_start=tick(30), seam=tick(130) if split else 0,
             probe_lo=tick(140) if arm == "c" else 0, probe_hi=tick(145) if arm == "c" else 0,
             resume=tick(resume) if split else 0, work_end=tick(done), end=tick(340))
        emit("PI", id=i, high_issue=tick(5), high_len=tick(20), high_wr=14335, high_join=tick(high_join),
             low_issue=tick(high_join+3), low_len=tick(high_join+20), low_wr=12543, low_join=tick(320),
             probe=probe, terminal=8 if i in (0, 3, 6) else 1, ack_mid=642816, ack_end=669696)
        emit("CHECK", id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, input_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=12, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Checkpoint(unittest.TestCase):
    def test_joins(self):
        self.assertEqual(runner.IMAGES[TARGET], (671744, "a57660736cacd51d3bd272fcd4bfcace046e05207d8070d9c0ee8f36c321a23e"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_split_checkpoint_log"), modules.index("q8_capture_log"))
        for physical in (False, True):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            r = wire.result(TARGET, 0)
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["measured_ids"], list(range(2, 12)))
            cases = r["cases"]
            self.assertEqual([c["id"] for c in cases if c["hit"]], [1, 3])
            self.assertEqual(cases[1]["stamp"]["probe_hi"], 0)
            self.assertEqual(cases[3]["pi"]["probe"], 8)
            self.assertEqual([c["id"] for c in cases if not c["terminal_busy"]], [0, 3, 6])
            for c in cases:
                self.assertEqual(c["total"], c["issue"] + c["work"] + c["tail"])
                self.assertEqual((c["high_issue"], c["high_to_low"], c["low_issue"]), (15, 3, 17))
                self.assertEqual(c["terminal_part"], "low" if c["hit"] else "high")
                switch = c["high_join"] + c["high_to_low"] + c["low_issue"]
                self.assertEqual(c["tail"], c["low_join"] + c["release"] + (0 if c["hit"] else switch))
                if c["arm"] == "u":
                    self.assertEqual((c["first_half"], c["second_half"], c["seam"]), (None, None, 0))
                else:
                    self.assertEqual(c["work"], c["first_half"] + c["seam"] + c["second_half"])
                    self.assertEqual(c["seam"], c["pre_probe"] + c["probe"] + c["resume_gap"]
                                     + (switch if c["hit"] else 0))

    def test_invalid(self):
        raw = receipt()
        for src, dst in ((b"v6splitcp1", b"v6splitcp2"), (b"cut=32", b"cut=16"),
                         (b"cart_low=0x1009cf00", b"cart_low=0x100a0000"), (b"imem=80", b"imem=0"),
                         (b"warm=0", b"warm=1"), (b"hit=1", b"hit=0"), (b"total=340", b"total=330"),
                         (b"seam=0,", b"seam=1,"), (b"probe_lo=0,", b"probe_lo=3,"),
                         (b"high_wr=14335", b"high_wr=14336"), (b"low_wr=12543", b"low_wr=12544"),
                         (b"high_join=5,", b"high_join=9,"), (b"low_len=25,", b"low_len=41,"),
                         (b"high_join=3125,", b"high_join=3100,"), (b"low_join=175,", b"low_join=140,"),
                         (b"probe=8,", b"probe=9,"), (b"probe=3,", b"probe=0,"), (b"probe=3,", b"probe=7,"),
                         (b"terminal=8,", b"terminal=12,"), (b"ack_mid=642816", b"ack_mid=657152"),
                         (b"ack_end=669696", b"ack_end=655360"), (b"window=500", b"window=340"),
                         (b"input_bad=0", b"input_bad=1"), (b"raw_bad=0", b"raw_bad=1"),
                         (b"dmem_bad=0", b"dmem_bad=1"), (b"pi_bad=0", b"pi_bad=1"),
                         (b"logit_bad=0", b"logit_bad=1"), (b"guard_bad=0", b"guard_bad=1"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw+raw, raw[:-1], raw.replace(b"V6CP,PI", b"V6AD,PI", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6CP,FAIL,reason=checkpoint_status\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.143
