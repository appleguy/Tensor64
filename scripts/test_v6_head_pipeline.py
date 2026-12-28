"""V6HP ordered signed head controls and timing checks, offline only."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-head-pipeline"


def receipt(image_c=True):
    lines, emit = packet("V6HP")
    mode = "image_c" if image_c else "fallback"
    off, on = (0x5b000000, 0x5b060000) if image_c else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if image_c else 0, ok=1)
    emit("BOOT", build="v6headpipe28", memory=8388608, schema=1, cases=16)
    emit("PLAN", impl="dppddppdpddppddp", arms="iiiiaaaaaaaaiiii", rows=104, tiles=39,
         cart="0x100a1000", dram="0x00600040")
    emit("PREP", shape="head6", scale="signed", bytes=65520, repack=6000, act=960, setup=512)
    for i, impl in enumerate("dppddppdpddppddp"):
        a = int(4 <= i < 12)
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if image_c else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=20000, ok=1)
        emit("CASE", id=i, shape="head6", scale="signed", impl=impl, arm="a" if a else "i",
             warm=int(i != 0), tiles=39, bytes=a*65520, setup=30000, imem=154, issue=50, work=19000,
             tail=100, total=19150)
        t = 100000*i-10
        emit("STAMP", id=i, start=t % 2**32, work_start=t+50, prime_end=t+110,
             tail_start=t+(17010 if impl=="p" else 18010), sp_end=t+19010, work_end=t+19050, end=t+19150)
        pending = a*(i % 2)
        emit("PI", id=i, wr_len=a*65519, len=a*10, len_end=a*15, first=a, last=pending, final=0,
             busy=a, busy_lo=19060 if pending else a*45, idle_hi=a*19100)
        emit("CHECK", id=i, raw=312, logits=104, raw_bad=0, logit_bad=0, guard_bad=0,
             dmem_bad=0, input_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=16, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class HeadPipeline(unittest.TestCase):
    def test_signed_strip_and_dual(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            999424, "20120fec75aff7054cf6894ef5d15c137ee28a8108df144efccb3bac7777533d"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_signed_pi_log"), modules.index("v6_head_pipeline_log"))
        self.assertLess(modules.index("v6_head_pipeline_log"), modules.index("q8_capture_log"))
        for image_c in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(image_c))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], image_c)
            self.assertEqual(list(result["preparation"]), ["head6/signed"])
            cases = result["cases"]
            self.assertEqual([c["id"] for c in cases if not c["warm"]], [0])
            self.assertEqual([c["drain"] for c in cases[:2]], [1000, 2000])
            self.assertEqual([c["bytes"] for c in cases], [0]*4+[65520]*8+[0]*4)
            self.assertEqual(cases[0]["stamp"]["work_start"], 40)
            for case in cases:
                self.assertEqual(case["work"], case["prime"]+case["body"]+case["drain"]+case["epilogue"])
                self.assertEqual(case["total"], case["issue"]+case["work"]+case["tail"])

    def test_reject_unmatched_or_corrupt(self):
        raw = receipt()
        for src, dst in ((b"v6headpipe28", b"v6signedpi27"), (b"cases=16", b"cases=48"),
                         (b"dppddppd", b"dppppppd"), (b"iiiiaa", b"iaaiaa"),
                         (b"0x100a1000", b"0x10081000"), (b"repack=6000", b"repack=0"),
                         (b"scale=signed", b"scale=fixedpos"), (b"impl=p,arm", b"impl=d,arm"),
                         (b"warm=1", b"warm=0"), (b"imem=154", b"imem=30000"), (b"imem=154", b"imem=0"),
                         (b"window=20000", b"window=19150"), (b"prime_end=100", b"prime_end=40"),
                         (b"sp_end=19000", b"sp_end=19040"), (b"tail=100", b"tail=101"),
                         (b"wr_len=65519", b"wr_len=65520"), (b"busy_lo=19060", b"busy_lo=18000"),
                         (b"raw=312", b"raw=104"), (b"logits=104", b"logits=64"),
                         (b"dmem_bad=0", b"dmem_bad=1"), (b"V6HP,STAMP,", b"V6X,STAMP,"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw + raw, raw[:-1], raw.replace(b"V6HP,PREP", b"V6HP,OTHER", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6HP,FAIL,reason=imem_geometry\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.93
