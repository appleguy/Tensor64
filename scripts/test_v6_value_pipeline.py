"""V6VP SP setup, expansion traffic and CPU-control receipt checks."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-value-pipeline"


def receipt(image_c=True):
    lines, emit = packet("V6VP")
    mode = "image_c" if image_c else "fallback"
    off, on = (0x5b000000, 0x5b060000) if image_c else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if image_c else 0, ok=1)
    emit("BOOT", build="v6pipe28", memory=8388608, schema=1, cases=8)
    emit("PLAN", arms="ci/pi/ca/pa/pa/ca/pi/ci", repeats=1, rows=64, cols=768, bytes=52224,
         cart="0x10081000", dram="0x00600040", cache="cold")
    for i, impl in enumerate("cpcppcpc"):
        a, p = int(2 <= i < 6), int(impl == "p")
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if image_c else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=451000, ok=1)
        emit("CASE", id=i, impl=impl, arm="a" if a else "i", first=int(i == 0),
             bytes=52224*a, issue=120, work=450000, tail=180, total=450300)
        t = i*500000-80
        emit("STAMP", id=i, start=t % 2**32, work_start=t+120, work_end=t+450120, end=t+450300)
        emit("PI", id=i, len=65*a, len_end=85*a, first=a, last=0, final=0, busy=a,
             busy_lo=105*a, idle_hi=450250*a)
        emit("SP", id=i, batches=p*96, **{"in": p*96*2*272}, out=p*768*64*4, setup=p*310,
             code=p*632, lut=p*1024, guard_bad=0, words_bad=0, idle=1)
        emit("CHECK", id=i, logits=64, logit_bad=0, guard_bad=0, input_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=8, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class ValuePipeline(unittest.TestCase):
    def test_arms_and_sp_traffic(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            589824, "9062bd80f7394d7356710e4ad9ebe2a28ce5a46b09679cd9fa9157f0fde805e3"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_value_q8_log"), modules.index("v6_value_pipeline_log"))
        self.assertLess(modules.index("v6_value_pipeline_log"), modules.index("q8_capture_log"))
        for image_c in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(image_c))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], image_c)
            cases = result["cases"]
            self.assertEqual([c["id"] for c in cases if c["sp"]["batches"]], [1, 3, 4, 6])
            self.assertEqual([c["id"] for c in cases if c["bytes"]], [2, 3, 4, 5])
            self.assertEqual(cases[1]["sp"]["in"], 52224)
            self.assertEqual(cases[1]["sp"]["out"], 196608)
            self.assertEqual(cases[1]["total"], 450300)

    def test_pipeline_invalid(self):
        raw = receipt()
        for src, dst in ((b"v6pipe28", b"v6ord28"), (b"ci/pi/ca", b"ci/ci/ca"),
                         (b"impl=p", b"impl=c"), (b"SP,id=1", b"SP,id=0"),
                         (b"batches=96", b"batches=95"), (b"in=52224", b"in=0"),
                         (b"out=196608", b"out=52224"), (b"code=632", b"code=640"),
                         (b"setup=310", b"setup=450000"), (b"setup=310", b"setup=0"),
                         (b"setup=0", b"setup=5"), (b"lut=1024", b"lut=0"),
                         (b"words_bad=0", b"words_bad=1"), (b"guard_bad=0", b"guard_bad=1"),
                         (b"idle=1", b"idle=0"), (b"V6VP,SP,", b"V6Y,SP,"),
                         (b"work_start=40,", b"work_start=41,"), (b"logits=64", b"logits=128"),
                         (b"len_end=85", b"len_end=121"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6VP,FAIL,reason=sp_timeout\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.94
