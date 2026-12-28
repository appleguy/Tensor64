"""HAC operator receipt checks without a console, ROM, or capture files."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "haidass-acc"


def receipt(image_c=True):
    lines, emit = packet("HAC")
    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if image_c else "fallback"
    on, off = (0x5b060000, 0x5b000000) if image_c else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if image_c else 0, ok=1)
    emit("BOOT", build="hac28r1", memory=8388608, schema=1, cases=10)
    emit("PLAN", arms="ababbabaab", rows=4, outputs=64, k=512, cart="0x105bb480", dram="0x006a3ef0",
         bytes=16512, sp_bytes=25856, requests=122)
    for i, arm in enumerate("ababbabaab"):
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if image_c else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=15100, ok=1)
        emit("CASE", id=i, arm=arm, warmup=int(i<2), imem=1608 if arm=="a" else 1848, setup=802,
             pi=15000, submit=32, wait=32100, total=32132)
        t = 100000*i-1000  # first Count wraps between len0 and len1
        emit("STAMP", id=i, setup0=t % 2**32, setup1=(t+802) % 2**32, pi0=(t+941) % 2**32,
             len0=(t+997) % 2**32, len1=t+1011, pi1=t+15941, sp0=t+16101, issued=t+16133, sp1=t+48233)
        emit("IO", id=i, wr_len=16511, first=1, idle=8, before=3 if i else 1, after=3)
        emit("CHECK", id=i, words=256, out_bad=0, pi_bad=0, guard_bad=0, act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    emit("END", mode=mode, cases=10, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class HaidassAcc(unittest.TestCase):
    def test_pin_and_loader(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            6029312, "d0ab7eb23e52f7e83e15a793bcc944a0eef0da907d530e98b8cdcb9972644b01"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_value_rsp_log"), modules.index("haidass_acc_log"))
        self.assertLess(modules.index("haidass_acc_log"), modules.index("q8_capture_log"))

    def test_wrap_and_warmup_order(self):
        for physical in (True, False):
            raw = receipt(physical)
            result = runner.logs.verify(TARGET, raw)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(result["warmup_ids"], [0, 1])
            self.assertEqual(result["measured_ids"], list(range(2, 10)))
            self.assertEqual("".join(c["arm"] for c in result["cases"] if not c["warmup"]), "abbabaab")
            self.assertEqual(result["cases"][0]["stamp"]["len1"], 11)
            self.assertEqual(result["cases"][0]["total"], 32132)
            self.assertEqual(len(result["profiles"]), 10)
            self.assertEqual(result["terminal"], runner.logs.terminals(TARGET)[int(not physical)])
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(raw.replace(b"\n", b"\r\n\0").rstrip(b"\0"))
            self.assertEqual(wire.result(TARGET, 0), result)
            with self.assertRaises(ValueError):
                runner.logs.verify("v6-value-a12", raw)

    def test_reject_plan_profiles_and_counters(self):
        raw = receipt()
        for src, dst in (("hac28r1", "hac28r2"), ("arms=ababbabaab", "arms=ababbaabba"),
                         ("cart=0x105bb480", "cart=0x105bb481"), ("dram=0x006a3ef0", "dram=0x006a3ee0"),
                         ("bytes=16512", "bytes=16513"), ("sp_bytes=25856", "sp_bytes=25855"),
                         ("requests=122", "requests=120"), ("PROFILE,id=1,", "PROFILE,id=2,"),
                         ("fast_end=1527119872", "fast_end=0"), ("window=15100", "window=15000"),
                         ("window=15100", "window=15299"), ("CASE,id=2,arm=a", "CASE,id=2,arm=b"),
                         ("warmup=1", "warmup=0"), ("imem=1608", "imem=1848"),
                         ("setup=802", "setup=801"), ("pi=15000", "pi=14999"),
                         ("submit=32", "submit=33"), ("wait=32100", "wait=32101"),
                         ("total=32132", "total=32131"), ("STAMP,id=0", "STAMP,id=1"),
                         ("setup0=4294966296", "setup0=4294967296"), ("setup1=4294967098", "setup1=0"),
                         ("len0=4294967293", "len0=20"), ("len1=11", "len1=14941"),
                         ("pi1=14941", "pi1=14942"), ("issued=15133", "issued=15132"),
                         ("sp1=47233", "sp1=-1"), ("IO,id=0", "IO,id=1"), ("wr_len=16511", "wr_len=16512"),
                         ("first=1", "first=4"), ("first=1", "first=0"), ("idle=8", "idle=9"),
                         ("before=1", "before=5"), ("after=3", "after=1"), ("after=3", "after=7"),
                         ("CHECK,id=9", "CHECK,id=8"), ("words=256", "words=255"),
                         ("errors=0", "errors=1"), ("restored=1\n", "restored=0\n"),
                         ("END,mode=image_c", "END,mode=fallback")):
            with self.subTest(src=src, dst=dst):
                self.assertIn(src.encode(), raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, raw.replace(src.encode(), dst.encode(), 1))
        for k in ("out", "pi", "guard", "act", "dmem", "imem"):
            with self.subTest(check=k), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace((k+"_bad=0").encode(), (k+"_bad=1").encode(), 1))

    def test_reject_failures_and_extra_rows(self):
        for line in (b"HAC,FAIL,reason=lease\n", b"HAC,END,mode=image_c,cases=10,errors=1,restored=1\n"):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(line)
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(TARGET, 0)
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, line+receipt())
        for raw in (receipt() + receipt(), receipt()[100:], receipt().replace(b"HAC,IO,", b"V6A,IO,", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.58
