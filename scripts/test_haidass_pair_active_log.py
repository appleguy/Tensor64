"""HRA checks for one PI issue spanning one or two SP commands."""
import unittest

from scripts.test_q8_capture import runner
from scripts.test_v6_paired_runs import packet
import haidass_row_pair_log as pair


TARGET = "haidass-pair-active"


def receipt(physical=True):
    lines, emit = packet("HRA")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="hra28r1", memory=8388608, schema=1, cases=56)
    emit("PLAN", **pair.ACTIVE_PLAN)
    for mapping in pair.MAPS:
        emit("MAP", **mapping)
    # Include first-poll completion, PI before/after SP and a PI read that
    # stays live from command zero's last poll through command one's setup.
    reads = iter([(400, 600), (120, 200), (350, 400), (400, 900), (850, 900), (900, 970), (120, 400)]*2)
    for i, arm in enumerate("cdCDcdCDDCdccdCDDCdccdCDDCdc"*2):
        site, rep = divmod(i, 28)
        active = int(arm.isupper())
        count = 2 if arm.lower() == "c" else 1
        if arm == "C":
            prev, done = next(reads)
        elif arm == "D":
            prev, done = (400, 500) if site else (120, 400)
        else:
            prev = done = 20
        stop = 900 if count == 2 else 400
        finish = max(stop, done)+30

        def tick(t):
            return ((i-2)*10000-600+t) % 2**32

        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=1200, ok=1)
        emit("CASE", id=i, site=site, arm=arm, warmup=int(rep < 4), active=active, commands=count,
             wall0=tick(0), len0=tick(10), len1=tick(20), pi_prev=tick(prev), pi1=tick(done),
             wall1=tick(finish+10), wall=finish+10, work=stop-50, tail=max(0, done-stop))
        emit("IO", id=i, first=active, at_sp=active, idle=8, wr_len=active*((53664, 57792)[site]-1))
        for j in range(count):
            a, b = (50, 400) if j == 0 else (500, 900)
            first_poll = done == b and prev in (120, 400)
            emit("CMD", id=i, i=j, imem=1816 if count == 2 else 2320, setup0=tick(a), setup1=tick(a+50),
                 sp0=tick(a+60), issued=tick(a+70), sp_prev=tick(a+70 if first_poll else b-50),
                 sp1=tick(b), end=tick(finish if j == count-1 else b+30), before=1, after=3)
        emit("CHECK", id=i, words=1792, carrier_bad=0, panel_bad=0, act_bad=0, out_bad=0,
             guard_bad=0, imem_bad=0, pi_bad=0, ok=1)
    emit("END", mode=mode, cases=56, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class PairActive(unittest.TestCase):
    def test_observations(self):
        self.assertEqual(runner.IMAGES[TARGET], (737280, "073f631c82c3369c3fbf3747cc7cce78a9c6e62e82b33554d1a970a698fbc0da"))
        for physical in (False, True):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(result["warmup_ids"], [0, 1, 2, 3, 28, 29, 30, 31])
            self.assertEqual(len(result["measured_ids"]), 48)
            cases = result["cases"]
            self.assertEqual(sum(len(c["cmds"]) for c in cases), 84)
            self.assertEqual((cases[2]["pi1"], cases[2]["pi"], cases[2]["pi_poll_width"]), (0, 600, 200))
            self.assertTrue(any(c["tail"] > 0 for c in cases))
            for case in cases:
                self.assertEqual(case["work"], 850 if case["commands"] == 2 else 350)
                self.assertEqual(case["wall"], 50+case["work"]+case["tail"]+40)
                self.assertEqual(case["pi"] > 0, bool(case["active"]))

    def test_rejected_receipts(self):
        raw = receipt()
        for src, dst in ((b"hra28r1", b"hrp28r1"), (b"rows=8", b"rows=4"),
                         (b"pi_bytes=53664", b"pi_bytes=57792"), (b"cart=679360", b"cart=573824"),
                         (b"id=28,site=1", b"id=28,site=0"), (b"arm=C", b"arm=c"),
                         (b"warmup=1", b"warmup=0"), (b"commands=2", b"commands=1"),
                         (b"wr_len=53663", b"wr_len=53664"), (b"wr_len=57791", b"wr_len=53663"),
                         (b"at_sp=1", b"at_sp=0"), (b"first=1", b"first=5"), (b"idle=8", b"idle=9"),
                         (b"work=850", b"work=880"), (b"tail=70", b"tail=0"), (b"wall=940", b"wall=939"),
                         (b"pi_prev=4294967096,pi1=0,", b"pi_prev=4294967046,pi1=0,"),
                         (b"pi1=0,", b"pi1=4294967146,"), (b"pi1=0,", b"pi1=4294967266,"),
                         (b"pi_prev=9520,pi1=9800", b"pi_prev=9700,pi1=9800"),
                         (b"pi_prev=39520,pi1=39600", b"pi_prev=39520,pi1=39790"),
                         (b"setup0=39900,", b"setup0=39830,"), (b"sp_prev=39750", b"sp_prev=39800"),
                         (b"window=1200", b"window=940"), (b"imem=2320", b"imem=1816"),
                         (b"before=1", b"before=5"), (b"after=3", b"after=1"),
                         (b"words=1792", b"words=896"), (b"pi_bad=0", b"pi_bad=1"),
                         (b"carrier_bad=0", b"carrier_bad=1"), (b"guard_bad=0", b"guard_bad=1"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw+raw, raw[:-1], raw.replace(b"HRA,CMD", b"HRP,CMD", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HRA,FAIL,reason=setup\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.130
