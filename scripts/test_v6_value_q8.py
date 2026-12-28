"""Exercise V6V through the shared capture entry point without a console."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


def receipt(physical=True):
    lines, emit = packet("V6V")
    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6val27", memory=8388608, schema=1, cases=16)
    emit("PLAN", arms="ci/ti/ta/ca/ca/ta/ti/ci", repeats=2, rows=64, cols=768, bytes=52224,
         cart="0x10081000", dram="0x00600040", cache="cold")
    for i, impl in enumerate("cttccttc"*2):
        active = int(2 <= i%8 < 6)
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=451000, ok=1)
        emit("CASE", id=i, impl=impl, arm="a" if active else "i", first=int(i == 0),
             bytes=52224*active, issue=120, work=450000, tail=180, total=450300)
        t = i*500000-80
        emit("STAMP", id=i, start=t%2**32, work_start=t+120, work_end=t+450120, end=t+450300)
        pending = active and i%2
        emit("PI", id=i, len=65*active, len_end=85*active, first=active, last=pending, final=0, busy=active,
             busy_lo=450140 if pending else 105*active, idle_hi=450250*active)
        emit("CHECK", id=i, logits=64, logit_bad=0, guard_bad=0, input_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=16, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class ValueQ8(unittest.TestCase):
    fixture = "v6-value-q8"

    def test_bundle(self):
        self.assertEqual(runner.IMAGES[self.fixture], (
            589824, "7801eeab49a3a0ec5c43e628d0423b0e69a0743eec213e75b292f0e176bf340b"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("v6_consumer_pi_log"), sources.index("v6_value_q8_log"))
        self.assertLess(sources.index("v6_value_q8_log"), sources.index("q8_capture_log"))

    def test_shared_replay(self):
        for physical in (False, True):
            result = runner.logs.verify(self.fixture, receipt(physical))
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(len(result["profiles"]), 16)
            cases = result["cases"]
            self.assertEqual([c["id"] for c in cases if c["first"]], [0])
            self.assertEqual(cases[0]["stamp"]["work_start"], 40)
            self.assertEqual(sum(c["bytes"] for c in cases), 417792)
            self.assertEqual(sum(c["check"]["logits"] for c in cases), 1024)
            self.assertEqual(sum(c["pi"]["busy"] for c in cases), 8)
            self.assertEqual([c["pi"]["last"] for c in cases if c["bytes"]], [0, 1]*4)
            for c in cases:
                self.assertEqual(c["total"], c["issue"]+c["work"]+c["tail"])

    def test_invalid(self):
        raw = receipt()
        for src, dst in ((b"schema=1", b"schema=2"), (b"v6val27", b"v6body27"), (b"cases=16", b"cases=15"),
                         (b"arms=ci/ti", b"arms=ti/ci"), (b"repeats=2", b"repeats=1"),
                         (b"rows=64", b"rows=128"), (b"cols=768", b"cols=512"), (b"cache=cold", b"cache=warm"),
                         (b"0x10081000", b"0x10080000"), (b"0x00600040", b"0x00600000"),
                         (b"PROFILE,id=1,", b"PROFILE,id=0,"), (b"window=451000", b"window=450300"),
                         (b"fast_on=1527119872", b"fast_on=0"), (b"impl=c", b"impl=t"), (b"arm=a", b"arm=i"),
                         (b"CASE,id=8,impl=c,arm=i,first=0", b"CASE,id=8,impl=c,arm=i,first=1"),
                         (b"bytes=52224,issue", b"bytes=52223,issue"), (b"bytes=0,issue", b"bytes=52224,issue"),
                         (b"STAMP,id=0", b"STAMP,id=1"), (b"work_start=40,", b"work_start=41,"),
                         (b"work_end=450040", b"work_end=39"), (b"total=450300", b"total=450301"),
                         (b"len_end=85", b"len_end=121"), (b"idle_hi=450250", b"idle_hi=450301"),
                         (b"busy_lo=450140", b"busy_lo=450000"), (b"len=0,", b"len=5,"),
                         (b"last=0,final=0", b"last=0,final=8"), (b"CHECK,id=15", b"CHECK,id=14"),
                         (b"logits=64", b"logits=0"), (b"errors=0", b"errors=1"), (b"restored=1\n", b"restored=0\n")):
            with self.subTest(src=src):
                self.assertIn(src, raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture, raw.replace(src, dst, 1))
        for name in ("logit", "guard", "input", "pi"):
            key = (name+"_bad=").encode()
            with self.subTest(name=name), self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(key+b"0", key+b"1", 1))


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.45
