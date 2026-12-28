"""Exercise ordered Q8 value layouts through the shared capture entry point without a console."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


def receipt(physical=True, *, variant="V6V"):
    lines, emit = packet(variant)
    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    build, order, repeats = {
        "V6V": ("v6val27", "ci/ti/ta/ca/ca/ta/ti/ci", 2),
        "V6U": ("v6multi28", "ti/di/ta/da/da/ta/di/ti/si/mi/sa/ma/ma/sa/mi/si", 1),
        "V6Z": ("v6dec28", "ti/ci/hi/ta/ca/ha/ha/ca/ta/hi/ci/ti", 1),
        "V6Y": ("v6ord28", "ti/ci/si/ni/ta/ca/sa/na/na/sa/ca/ta/ni/si/ci/ti", 1),
        "V6VB": ("v6blk28", "ci/pi/bi/ca/pa/ba/ba/pa/ca/bi/pi/ci", 1),
        "V6X32": ("v6x3228", "bi/si/si/bi/ba/sa/sa/ba/bi/si/si/bi", 1),
        "V6VT": ("v6prm28", "ti/bi/mi/si/ta/ba/ma/sa/sa/ma/ba/ta/si/mi/bi/ti", 1),
        "V6XP": ("v6xpr28", "bi/xi/si/pi/ba/xa/sa/pa/pa/sa/xa/ba/pi/si/xi/bi", 1),
    }[variant]
    cases = order.split("/") * repeats
    emit("BOOT", build=build, memory=8388608, schema=1, cases=len(cases))
    emit("PLAN", arms=order, repeats=repeats, rows=64, cols=768, bytes=52224,
         cart="0x10081000", dram="0x00600040", cache="cold")
    for i, (impl, arm) in enumerate(cases):
        active = int(arm == "a")
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=451000, ok=1)
        t = i*500000-80
        if variant in ("V6VT", "V6XP"):
            emit("SETUP", id=i, start=(t-910)%2**32, cache_end=(t-310)%2**32, profile_end=(t-50)%2**32)
        emit("CASE", id=i, impl=impl, arm=arm, first=int(i == 0),
             bytes=52224*active, issue=120, work=450000, tail=180, total=450300)
        emit("STAMP", id=i, start=t%2**32, work_start=t+120, work_end=t+450120, end=t+450300)
        pending = active and i%2
        emit("PI", id=i, len=65*active, len_end=85*active, first=active, last=pending, final=0, busy=active,
             busy_lo=450140 if pending else 105*active, idle_hi=450250*active)
        pair = variant in ("V6U", "V6VT") and impl in "ms" or variant == "V6XP" and impl in "sp"
        emit("CHECK", id=i, logits=128 if pair else 64,
             logit_bad=0, guard_bad=0, input_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=len(cases), errors=0, restored=1)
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


class ValuePrompt(unittest.TestCase):
    fixture = "v6-value-prompt"

    def test_prompt_replay(self):
        for physical in (False, True):
            raw = receipt(physical, variant="V6VT")
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(raw)
            result = wire.result(self.fixture, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(len(result["profiles"]), 16)
            for case in result["cases"]:
                self.assertEqual([case["setup"][k] for k in ("cache", "profile", "gap")], [600, 260, 50])
                self.assertEqual(case["check"]["logits"], 128 if case["impl"] in "ms" else 64)

    def test_prompt_invalid(self):
        raw = receipt(variant="V6VT")
        for src, dst in ((b"ti/bi/mi", b"bi/ti/mi"), (b"v6prm28", b"v6blk28"),
                         (b"SETUP,id=1", b"SETUP,id=0"), (b"cache_end=499610", b"cache_end=499910"),
                         (b"profile_end=499870", b"profile_end=499999"),
                         (b"CHECK,id=2,logits=128", b"CHECK,id=2,logits=64"),
                         (b"CHECK,id=5,logits=64", b"CHECK,id=5,logits=128")):
            self.assertIn(src, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(src, dst, 1))


class ValueExactPair(unittest.TestCase):
    fixture = "v6-value-exact-pair"

    def test_pair_replay(self):
        self.assertEqual(runner.IMAGES[self.fixture], (
            589824, "d1d77f5808154d10c4ab3fb8e2a7d71d75c7f862e8bae66012ef81ca0c44a0a3"))
        for physical in (False, True):
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(receipt(physical, variant="V6XP"))
            r = wire.result(self.fixture, 0)
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual([c["first"] for c in r["cases"]], [1]+[0]*15)
            self.assertEqual([c["bytes"] for c in r["cases"]], [0]*4+[52224]*8+[0]*4)
            self.assertEqual([c["check"]["logits"] for c in r["cases"]],
                             [64, 64, 128, 128]*2+[128, 128, 64, 64]*2)
            for c in r["cases"]:
                self.assertEqual([c["setup"][k] for k in ("cache", "profile", "gap")], [600, 260, 50])

    def test_pair_invalid(self):
        raw = receipt(variant="V6XP")
        for src, dst in ((b"bi/xi", b"xi/bi"), (b"v6xpr28", b"v6prm28"),
                         (b"impl=p,arm=i", b"impl=s,arm=i"), (b"first=1", b"first=0"),
                         (b"SETUP,id=1", b"SETUP,id=0"), (b"cache_end=499610", b"cache_end=499910"),
                         (b"CHECK,id=1,logits=64", b"CHECK,id=1,logits=128"),
                         (b"CHECK,id=3,logits=128", b"CHECK,id=3,logits=64"),
                         (b"V6XP,CHECK", b"V6X32,CHECK"), (b"V6XP,PI", b"V6VT,PI"),
                         (b"pi_bad=0", b"pi_bad=1")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, self.fixture)
        wire.text.extend(b"V6XP,FAIL,reason=oracle\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(self.fixture, 0)


class ValueBlock(unittest.TestCase):
    fixture = "v6-value-block"

    def test_block_replay(self):
        self.assertEqual(runner.IMAGES[self.fixture], (
            589824, "7576f4ba4271e2be39ad550fd4b7a80ad305970d40bf80e145d5cac32203585c"))
        for physical in (False, True):
            raw = receipt(physical, variant="V6VB")
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(raw.replace(b"\n", b"\r\n\0").rstrip(b"\0"))
            result = wire.result(self.fixture, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(len(result["profiles"]), 12)
            for impl in "cpb":
                cases = [c for c in result["cases"] if c["impl"] == impl]
                self.assertEqual([c["bytes"] for c in cases], [0, 52224, 52224, 0])
                self.assertEqual([c["check"]["logits"] for c in cases], [64]*4)

    def test_block_invalid(self):
        raw = receipt(variant="V6VB")
        for src, dst in ((b"ci/pi/bi", b"ci/bi/pi"), (b"v6blk28", b"v6ord28"),
                         (b"impl=b", b"impl=p"), (b"logits=64", b"logits=128"),
                         (b"bytes=52224", b"bytes=52223"), (b"restored=1", b"restored=0")):
            self.assertIn(src, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(src, dst, 1))


class ValueMulti(unittest.TestCase):
    fixture = "v6-value-multi"

    def test_multi_replay(self):
        self.assertEqual(runner.IMAGES[self.fixture], (
            589824, "8ae597685813b99db66ceeea28c89687268e19c6025d0bd7a22de46694fca12c"))
        for physical in (False, True):
            raw = receipt(physical, variant="V6U")
            result = runner.logs.verify(self.fixture, raw)
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(raw.replace(b"\n", b"\r\n\0").rstrip(b"\0"))
            self.assertEqual(wire.result(self.fixture, 0), result)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(len(result["profiles"]), 16)
            cases = result["cases"]
            self.assertEqual([c["id"] for c in cases if c["first"]], [0])
            self.assertEqual(cases[0]["stamp"]["work_start"], 40)
            self.assertEqual(sum(c["check"]["logits"] for c in cases), 1536)
            for impl in "tdsm":
                arm = [c for c in cases if c["impl"] == impl]
                self.assertEqual([c["bytes"] for c in arm], [0, 52224, 52224, 0])
                self.assertEqual([c["check"]["logits"] for c in arm], [128 if impl in "sm" else 64]*4)

    def test_multi_invalid(self):
        raw = receipt(variant="V6U")
        for src, dst in ((b"v6multi28", b"v6val27"), (b"ti/di/ta", b"ti/ti/ta"), (b"repeats=1", b"repeats=2"),
                         (b"cache=cold", b"cache=warm"), (b"impl=d", b"impl=t"), (b"impl=m", b"impl=s"),
                         (b"impl=s,arm=i,first=0", b"impl=s,arm=i,first=1"),
                         (b"CHECK,id=1,logits=64", b"CHECK,id=1,logits=128"),
                         (b"CHECK,id=9,logits=128", b"CHECK,id=9,logits=64"),
                         (b"impl=m,arm=a,first=0,bytes=52224", b"impl=m,arm=a,first=0,bytes=104448"),
                         (b"window=451000", b"window=450300"), (b"work_start=40,", b"work_start=41,"),
                         (b"busy_lo=450140", b"busy_lo=450000"), (b"len_end=85", b"len_end=121"),
                         (b"V6U,STAMP,", b"V6V,STAMP,"), (b"V6U,END,", b"V6V,END,"),
                         (b"restored=1\n", b"restored=0\n"), (b"logit_bad=0", b"logit_bad=1")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(src, dst, 1))
        for target, trace in ((self.fixture, receipt()), ("v6-value-q8", raw),
                              (self.fixture, raw+raw), (self.fixture, raw[:-1])):
            with self.subTest(target=target), self.assertRaises(ValueError):
                runner.logs.verify(target, trace)
        wire = runner.Wire(None, None, self.fixture)
        wire.text.extend(b"V6U,FAIL,reason=profile\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(self.fixture, 0)


class ValueDecode(unittest.TestCase):
    fixture = "v6-value-decode"

    def test_decode_replay(self):
        self.assertEqual(runner.IMAGES[self.fixture], (
            589824, "c7d4e9f15a9886f076a4af1cd9a7ccec6ab73c9d0e638db3d51fe169b2b52c32"))
        for physical in (False, True):
            raw = receipt(physical, variant="V6Z")
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(raw)
            result = wire.result(self.fixture, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(len(result["profiles"]), 12)
            cases = result["cases"]
            self.assertEqual([c["id"] for c in cases if c["first"]], [0])
            self.assertEqual("".join(c["impl"] for c in cases), "tchtchhcthct")
            self.assertEqual([c["bytes"] for c in cases], [0]*3 + [52224]*6 + [0]*3)
            self.assertEqual([c["check"]["logits"] for c in cases], [64]*12)

    def test_decode_invalid(self):
        raw = receipt(variant="V6Z")
        for src, dst in ((b"v6dec28", b"v6multi28"), (b"cases=12", b"cases=16"),
                         (b"ti/ci/hi", b"ti/hi/ci"), (b"cache=cold", b"cache=warm"),
                         (b"impl=h,arm=a", b"impl=c,arm=a"), (b"impl=c,arm=a", b"impl=c,arm=i"),
                         (b"CHECK,id=9,logits=64", b"CHECK,id=9,logits=128"),
                         (b"V6Z,STAMP,", b"V6U,STAMP,"), (b"V6Z,END,", b"V6V,END,"),
                         (b"window=451000", b"window=450300"), (b"work_end=450040", b"work_end=450041"),
                         (b"busy_lo=450140", b"busy_lo=450000"), (b"guard_bad=0", b"guard_bad=1")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, self.fixture)
        wire.text.extend(b"V6Z,FAIL,reason=profile\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(self.fixture, 0)


class ValueExact32(unittest.TestCase):
    fixture = "v6-value-exact32"

    def test_single_vector(self):
        self.assertEqual(runner.IMAGES[self.fixture], (
            589824, "ec9d821b7aaa1ac8aa79484f55d5a2736bff64f4aed4228a869a7450931c126e"))
        for physical in (False, True):
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(receipt(physical, variant="V6X32"))
            result = wire.result(self.fixture, 0)
            self.assertEqual(result["timing_usable"], physical)
            cases = result["cases"]
            self.assertEqual("".join(c["impl"] for c in cases), "bssb"*3)
            self.assertEqual([c["bytes"] for c in cases], [0]*4 + [52224]*4 + [0]*4)
            self.assertEqual([c["id"] for c in cases if c["first"]], [0])
            self.assertEqual([c["check"]["logits"] for c in cases], [64]*12)

    def test_exact32_invalid(self):
        raw = receipt(variant="V6X32")
        for src, dst in ((b"v6x3228", b"v6blk28"), (b"bi/si/si", b"si/bi/si"),
                         (b"impl=s,arm=a", b"impl=b,arm=a"), (b"first=1", b"first=0"),
                         (b"CHECK,id=1,logits=64", b"CHECK,id=1,logits=128"),
                         (b"work_start=40,", b"work_start=41,"),
                         (b"busy_lo=450140", b"busy_lo=450000"), (b"guard_bad=0", b"guard_bad=1"),
                         (b"V6X32,STAMP,", b"V6VB,STAMP,"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, self.fixture)
        wire.text.extend(b"V6X32,FAIL,reason=profile\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(self.fixture, 0)


class ValueOrdered(unittest.TestCase):
    fixture = "v6-value-ordered"

    def test_ordered_replay(self):
        self.assertEqual(runner.IMAGES[self.fixture], (
            589824, "8b03f1b613d4caa0b893604a064a44f3cc771bc58776130bc523b06e856648dc"))
        for physical in (False, True):
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(receipt(physical, variant="V6Y"))
            result = wire.result(self.fixture, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(len(result["profiles"]), 16)
            cases = result["cases"]
            self.assertEqual([c["id"] for c in cases if c["first"]], [0])
            self.assertEqual("".join(c["impl"] for c in cases), "tcsntcsnnsctnsct")
            self.assertEqual([c["bytes"] for c in cases], [0]*4 + [52224]*8 + [0]*4)
            self.assertEqual([c["check"]["logits"] for c in cases], [64]*16)

    def test_ordered_invalid(self):
        raw = receipt(variant="V6Y")
        for src, dst in ((b"v6ord28", b"v6dec28"), (b"cases=16", b"cases=12"),
                         (b"si/ni", b"ni/si"), (b"impl=s", b"impl=h"), (b"impl=n,arm=a", b"impl=n,arm=i"),
                         (b"CHECK,id=6,logits=64", b"CHECK,id=6,logits=128"),
                         (b"CHECK,id=13,logits=64", b"CHECK,id=13,logits=128"),
                         (b"logit_bad=0", b"logit_bad=11"), (b"work_start=40,", b"work_start=41,"),
                         (b"len_end=85", b"len_end=121"), (b"V6Y,STAMP,", b"V6Z,STAMP,"),
                         (b"V6Y,END,", b"V6U,END,"), (b"errors=0", b"errors=4")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(self.fixture, raw.replace(src, dst, 1))
        for line in (b"V6Y,FAIL,reason=profile\n", b"V6Z,END,mode=image_c,cases=12,errors=4,restored=1\n"):
            wire = runner.Wire(None, None, self.fixture)
            wire.text.extend(line)
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(self.fixture, 0)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.45
# V6U · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.78
# V6Z · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.84
# V6Y · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.86
# V6X32 · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.216
# V6XP · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.225
