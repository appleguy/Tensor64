"""Synthetic, checked SP layouts and Count intervals for the HAF command family."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet

TARGET = "haidass-acc-family"


def receipt():
    lines, emit = packet("HAF")
    emit("BOOT", build="haf28r1", memory=8388608, schema=1, shapes=3, cases=30)
    for shape, outputs, k, dram, out in (("w", 224, 512, 6962928, 7494640),
                                        ("m", 192, 512, 7309680, 7500016),
                                        ("l", 64, 1664, 7359216, 7511392)):
        strips, groups = outputs//32, k//64
        carrier = strips*groups*(1024+8)
        # Four sum arrays once, four activation reads per group, four outputs per strip.
        sp = carrier + 4*groups*4 + strips*(groups+1)*4*128
        requests = 4 + strips*(8 + groups-1 + 5*groups + 4)
        emit("PLAN", shape=shape, arms="ababbabaab", rows=4, outputs=outputs, k=k,
             dram=dram, act=7507952, sums=7507952+2*k, out=out, pitch=26880,
             bytes=carrier, sp_bytes=sp, requests=requests)
        for j, arm in enumerate("ababbabaab"):
            i = 10*"wml".index(shape)+j
            imem = (1616 if arm == "a" else 1856) - (8 if shape == "l" else 0)
            emit("CASE", id=i, shape=shape, arm=arm, warmup=int(j<2), imem=imem, setup=800,
                 submit=31, wait=120000, total=120031)
            t = 250000*i-920
            emit("STAMP", id=i, setup0=t % 2**32, setup1=(t+800) % 2**32,
                 sp0=(t+900) % 2**32, issued=t+931, sp1=t+120931)
            emit("IO", id=i, pi0=0, pi1=8, before=1 if i==0 else 3, after=3)
            emit("CHECK", id=i, words=4*outputs, out_bad=0, carrier_bad=0, guard_bad=0,
                 act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    emit("END", shapes=3, cases=30, errors=0, pi_idle=1)
    return ("\n".join(lines)+"\n").encode()


class Family(unittest.TestCase):
    def test_shapes_and_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (278528, "f3951e89be59eacd6c73a4843163ff29a9f4cf1758edfafd3f2f126e314b36ba"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("haidass_acc_family_log"), modules.index("q8_capture_log"))
        result = runner.logs.verify(TARGET, receipt())
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(receipt().replace(b"\n", b"\r\n\0").rstrip(b"\0"))
        self.assertEqual(wire.result(TARGET, 0), result)
        self.assertFalse(result["timing_usable"])
        self.assertEqual(len(result["plans"]), 3)
        self.assertEqual(result["warmup_ids"], [0,1,10,11,20,21])
        self.assertEqual(len(result["measured_ids"]), 24)
        cases = result["cases"]
        self.assertEqual(cases[0]["stamp"]["issued"], 11)
        self.assertEqual(sum(c["check"]["words"] for c in cases), 19200)
        for i in (0,10,20):
            self.assertEqual("".join(c["arm"] for c in cases[i:i+10] if not c["warmup"]), "abbabaab")

    def test_reject_changed_layout_endpoints_and_checks(self):
        raw = receipt()
        for a,b in (("haf28r1","haf28r2"), ("PLAN,shape=w","PLAN,shape=m"), ("ababbabaab","abbaabaabb"),
                    ("outputs=224","outputs=192"), ("k=1664","k=512"), ("dram=7309680","dram=7309688"),
                    ("sums=7511280","sums=7508976"), ("out=7494640","out=7494648"),
                    ("pitch=26880","pitch=26881"), ("bytes=57792","bytes=57784"),
                    ("sp_bytes=77312","sp_bytes=77311"), ("requests=338","requests=337"),
                    ("CASE,id=10","CASE,id=0"), ("arm=b","arm=a"), ("warmup=1","warmup=0"),
                    ("imem=1616","imem=1608"), ("setup=800","setup=799"), ("submit=31","submit=33"),
                    ("wait=120000","wait=120001"), ("total=120031","total=120030"),
                    ("STAMP,id=3","STAMP,id=2"), ("setup0=4294966376","setup0=4294967296"),
                    ("sp0=4294967276","sp0=15"), ("issued=11","issued=10"), ("sp1=120011","sp1=120010"),
                    ("IO,id=1","IO,id=0"), ("pi0=0","pi0=1"), ("pi1=8","pi1=12"),
                    ("before=1","before=5"), ("after=3","after=1"), ("after=3","after=11"),
                    ("CHECK,id=20","CHECK,id=19"), ("words=896","words=768"), ("words=256","words=255"),
                    ("pi_idle=1","pi_idle=0"), ("errors=0","errors=1"), ("ok=1","ok=0")):
            with self.subTest(value=a):
                self.assertIn(a.encode(), raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, raw.replace(a.encode(), b.encode(), 1))
        for k in ("out","carrier","guard","act","dmem","imem"):
            with self.subTest(check=k), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace((k+"_bad=0").encode(), (k+"_bad=1").encode(), 1))

    def test_reject_bad_terminal_and_mixed_receipts(self):
        for line in (b"HAF,FAIL,reason=lease\n", b"HAF,END,shapes=3,cases=30,errors=1,pi_idle=1\n"):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(line)
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(TARGET, 0)
        for raw in (receipt()+receipt(), receipt().replace(b"HAF,IO,", b"HAC,IO,", 1), receipt()[:-1]):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.67
