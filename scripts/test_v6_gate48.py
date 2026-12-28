"""Synthetic GATE4 row-48 USB receipts. No PI or console access."""
import unittest

from scripts.test_v6_paired_runs import packet
import v6_gate48_log as gate


TARGET = "v6-gate48"


def receipt(physical=True, busy=(8,)):
    lines, emit = packet("V6G48")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    order = "usccsusuccus"
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6g4828", memory=8388608, schema=1, cases=12)
    emit("PLAN", arms=order, rows=64, cols=768, tiles=24, cut=48, prefix=17408, suffix=11008,
         cart_prefix="0x1009bc00", cart_suffix="0x100a0000", dram="0x00600040", ack_start=170496)
    emit("PREP", repack_act=550, imem=120)
    for i, arm in enumerate(order):
        def tick(offset):
            # Case 3 straddles the Count wrap with probe_hi exactly zero.
            return ((i-3)*1000-192+offset) % 2**32

        split, check = arm != "u", arm == "c"
        hit = check and i not in busy
        probe = 8 if hit else 3 if check else 0
        resume = 220 if hit else 198 if check else 188
        done = resume+60 if split else 225
        idle = 195 if hit else done+10
        suffix_len = idle+20
        suffix_idle = done+15 if hit else suffix_len+100
        end = suffix_idle+10
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=500, ok=1)
        emit("CASE", id=i, arm=arm, warm=int(i >= 3), hit=int(hit), total=end)
        emit("STAMP", id=i, start=tick(0), work_start=tick(25), seam=tick(180) if split else 0,
             probe_lo=tick(184) if check else 0, probe_hi=tick(192) if check else 0,
             resume=tick(resume) if split else 0, work_end=tick(done), end=tick(end))
        emit("PI", id=i, prefix_issue=tick(6), prefix_len=tick(20), prefix_wr=17407,
             prefix_idle=tick(idle), prefix_join=tick(idle+3), suffix_issue=tick(idle+7),
             suffix_len=tick(suffix_len), suffix_wr=11007, suffix_idle=tick(suffix_idle),
             suffix_join=tick(suffix_idle+6), probe=probe, terminal=1 if i in (2, 3, 8) else 8,
             ack_mid=187904, ack_end=198912)
        emit("CHECK", id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, input_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=12, errors=0, restored=1)
    return lines


class Gate48(unittest.TestCase):
    def test_both_paths_and_clocks(self):
        for physical in (True, False):
            r = gate.verify(receipt(physical))
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["measured_ids"], list(range(3,12)))
            self.assertEqual(r["cases"][3]["stamp"]["probe_hi"], 0)
            self.assertEqual(r["cases"][3]["terminal_part"], "suffix")
            self.assertEqual(r["cases"][8]["terminal_part"], "prefix")
            for c in r["cases"]:
                self.assertEqual(c["total"], c["issue"]+c["work"]+c["tail"])
                self.assertEqual(c["issue"], 25)
                self.assertEqual(c["body"]+c["seam"], c["work"])
                switch = c["prefix_wait"]+c["prefix_join"]+c["prefix_to_suffix"]+c["suffix_issue"]
                self.assertEqual(c["tail"], c["suffix_wait"]+c["suffix_join"]+c["release"]
                                 + (0 if c["hit"] else switch))
                if c["arm"] == "u":
                    self.assertEqual((c["first_work"], c["last_work"], c["seam"]), (None, None, 0))
                else:
                    self.assertEqual(c["body"], c["first_work"]+c["last_work"])
                    self.assertEqual(c["seam"], c["pre_probe"] + c["probe"] + c["resume_gap"]
                                     + (switch if c["hit"] else 0))

    def test_bad_signatures_guards_acks_and_order(self):
        original = "\n".join(receipt())
        for src, dst in (("v6g4828", "wrong"), ("cut=48", "cut=32"), ("ack_start=170496", "ack_start=0"),
                         ("0x1009bc00", "0x100abc00"), ("warm=0", "warm=1"), ("hit=1", "hit=0"),
                         ("prefix_wr=17407", "prefix_wr=17408"), ("suffix_wr=11007", "suffix_wr=0"),
                         ("probe=3,", "probe=8,"), ("probe=8,", "probe=4,"), ("terminal=1", "terminal=4"),
                         ("ack_mid=187904", "ack_mid=170496"), ("ack_end=198912", "ack_end=187904"),
                         ("seam=0,", "seam=1,"), ("probe_hi=0,resume=28", "probe_hi=4,resume=28"),
                         ("prefix_idle=3,", "prefix_idle=6,"), ("suffix_idle=103,", "suffix_idle=75,"),
                         ("total=365", "total=364"), ("window=500", "window=200"),
                         ("dmem_bad=0", "dmem_bad=2"), ("pi_bad=0", "pi_bad=1"),
                         ("errors=0,restored=1", "errors=0,restored=0"), ("errors=0", "errors=1")):
            with self.subTest(src=src):
                self.assertIn(src, original)
                with self.assertRaises(ValueError):
                    gate.verify(original.replace(src, dst, 1).splitlines())
        with self.assertRaises(ValueError):
            gate.verify(receipt()[:-1])
        with self.assertRaises(ValueError):
            gate.verify(receipt()+[gate.END])


if __name__ == "__main__":
    unittest.main()

# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.200
