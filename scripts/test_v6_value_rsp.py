"""V6R protocol, wrap-safe timestamps and capture failures. No console I/O."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-value-rsp"


def receipt(image_c=True):
    lines, emit = packet("V6R")
    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if image_c else "fallback"
    on, off = (0x5b060000, 0x5b000000) if image_c else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if image_c else 0, ok=1)
    emit("BOOT", build="v6vrsp28", memory=8388608, schema=1, cases=16)
    emit("PLAN", arms="iaaiaiia", rows=64, cols=768, groups=24, strips=3,
         bytes=52224, cart="0x10081000", dram="0x00600040")
    for f, fixture in enumerate(("regular", "edge")):
        emit("PREP", fixture=fixture, act=57770, setup=104, code_bytes=352)
        for j, arm in enumerate("iaaiaiia"):
            i = 8*f+j
            active = int(arm == "a")
            emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if image_c else boot, restored=boot,
                 fast_on=on, fast_end=on, fast_off=off, window=81200, ok=1)
            emit("CASE", id=i, fixture=fixture, arm=arm, first=int(j == 0), bytes=52224*active,
                 issue=120, work=80200, tail=180, total=80500)
            t = 100000*i-100
            emit("STAMP", id=i, start=t % 2**32, work_start=t+120, work_end=t+80320, end=t+80500)
            pending = active and i % 2
            emit("PI", id=i, wr_len=52223*active, len=45*active, len_end=73*active,
                 first=active, last=1 if pending else 8*active, final=8*active, busy=active, busy_lo=80350 if pending else 95*active,
                 idle_hi=80454*active)
            emit("CHECK", id=i, dots=1536, logits=64, dot_bad=0, logit_bad=0, guard_bad=0, input_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=16, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class ValueRSP(unittest.TestCase):
    def test_pin_and_import_order(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            589824, "806a69067847fb7faca8e5a3d00b9a8319d9cbae52727a8fe2a5c71c635b110b"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_consumer_pi_log"), modules.index("v6_value_rsp_log"))
        self.assertLess(modules.index("v6_value_rsp_log"), modules.index("q8_capture_log"))

    def test_shared_entry(self):
        for image_c in (False, True):
            result = runner.logs.verify(TARGET, receipt(image_c))
            self.assertEqual(result["timing_usable"], image_c)
            self.assertEqual(list(result["prep"]), ["regular", "edge"])
            self.assertEqual(len(result["profiles"]), 16)
            cases = result["cases"]
            self.assertEqual([r["id"] for r in cases if r["first"]], [0, 8])
            self.assertEqual(cases[0]["stamp"]["work_start"], 20)
            self.assertEqual(sum(r["check"]["dots"] for r in cases), 24576)
            self.assertEqual(sum(r["check"]["logits"] for r in cases), 1024)
            self.assertEqual(sum(r["bytes"] for r in cases), 417792)
            for row in cases:
                self.assertEqual(row["issue"]+row["work"]+row["tail"], row["total"])
                self.assertEqual(row["pi"]["wr_len"], max(0, row["bytes"]-1))

    def test_a12_has_its_own_provenance(self):
        name="v6-value-a12"
        self.assertEqual(runner.IMAGES[name], (589824, "42766ff24166abad0aa7db447f0b1749ec2a5859a28f3d3d49d81aebc83f9e04"))
        for physical in (False,True):
            raw=receipt(physical).replace(b"V6R,",b"V6A,").replace(b"v6vrsp28",b"v6a12val")
            self.assertEqual(runner.logs.verify(name,raw)["timing_usable"],physical)
            for bad in (raw.replace(b"v6a12val",b"v6vrsp28"),receipt(physical),
                        raw.replace(b"V6A,PI",b"V6R,PI",1)):
                with self.assertRaises(ValueError):
                    runner.logs.verify(name,bad)

    def test_reject_changed_arms_counts_or_oracles(self):
        raw = receipt()
        for src, dst in ((b"v6vrsp28", b"v6val27"), (b"schema=1", b"schema=2"), (b"cases=16", b"cases=15"),
                         (b"arms=iaaiaiia", b"arms=iaaiiaai"), (b"groups=24", b"groups=8"),
                         (b"strips=3", b"strips=4"), (b"0x10081000", b"0x10080000"), (b"0x00600040", b"0x00600000"),
                         (b"PREP,fixture=edge", b"PREP,fixture=regular"), (b"act=57770", b"act=0"),
                         (b"setup=104", b"setup=0"), (b"code_bytes=352", b"code_bytes=344"),
                         (b"PROFILE,id=1,", b"PROFILE,id=2,"), (b"window=81200", b"window=80500"),
                         (b"fast_on=1527119872", b"fast_on=0"), (b"arm=a", b"arm=i"),
                         (b"fixture=edge,arm=i,first=1", b"fixture=edge,arm=i,first=0"),
                         (b"bytes=52224,issue", b"bytes=52223,issue"), (b"STAMP,id=0", b"STAMP,id=1"),
                         (b"work_start=20,", b"work_start=21,"), (b"work_end=80220,", b"work_end=19,"),
                         (b"end=80400", b"end=80401"), (b"issue=120", b"issue=121"),
                         (b"work=80200", b"work=80199"), (b"tail=180", b"tail=181"), (b"total=80500", b"total=80501"),
                         (b"wr_len=52223", b"wr_len=52224"), (b"wr_len=0", b"wr_len=1"),
                         (b"len_end=73", b"len_end=121"), (b"busy_lo=80350", b"busy_lo=80200"),
                         (b"idle_hi=80454", b"idle_hi=80501"), (b"last=8,final=8", b"last=8,final=0"),
                         (b"final=8", b"final=4"), (b"CHECK,id=15", b"CHECK,id=14"), (b"dots=1536", b"dots=0"),
                         (b"logits=64", b"logits=0"), (b"restored=1\n", b"restored=0\n")):
            with self.subTest(src=src):
                self.assertIn(src, raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for name in ("dot", "logit", "guard", "input", "pi"):
            key = (name+"_bad=").encode()
            with self.subTest(name=name), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(key+b"0", key+b"1", 1))

    def test_reject_failure_before_any_more_frames(self):
        for line in (b"V6R,FAIL,reason=sp_timeout\n", b"V6R,END,mode=image_c,cases=16,errors=1,restored=1\n"):
            wire = runner.Wire(None, None)
            wire.text.extend(line)
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(TARGET, 0)
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, line+receipt())


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.47
