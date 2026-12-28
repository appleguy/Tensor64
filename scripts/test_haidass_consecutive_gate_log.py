"""Offline HCG tests for both panel schedules and concurrent PI completion."""
import unittest

from scripts.test_q8_capture import runner
from scripts.test_v6_paired_runs import packet
import haidass_consecutive_gate_log as hcg


TARGET = "haidass-consecutive-gate"


def receipt(physical=True):
    lines, emit = packet("HCG")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="hcg28r1", memory=8388608, schema=1, cases=14)
    emit("PLAN", **hcg.PLAN)
    for i, base in enumerate((7488240, 4287024, 4422192, 4557360, 4692528, 4827696)):
        emit("ROW", i=i, base=base, panel=4981872+((i+5) % 6)*13312, paired=4981872+(i//2)*8448)
    for piece, (src, cart, dst, size) in enumerate(hcg.CUTS):
        emit("CUT", piece=piece, original=src, cart=cart, dest=dst, bytes=size)
    for case, arm in enumerate("cdcddccddccddc"):
        def tick(t):
            return (case*20000-3070+t) % 2**32

        def cmd(n, i, imem, t, prev=80):
            emit("CMD", id=case, slab=n, i=i, imem=imem, setup0=tick(t+20), setup1=tick(t+30),
                 sp0=tick(t+40), issued=tick(t+50), sp_prev=tick(t+prev), sp1=tick(t+100),
                 end=tick(t+(120 if n == 15 else 150)), before=1, after=3)

        end = 16230 if arm == "c" else 9090
        emit("PROFILE", id=case, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=end+200, ok=1)
        emit("CASE", id=case, arm=arm, warmup=int(case < 2), full0=tick(0), start=tick(1000),
             wide1=tick(end-960), full1=tick(end), reformat=780 if arm == "c" else 390,
             wide=end-1960, charged=end-1000, full=end)
        for piece in range(10):
            t = piece*100
            emit("READ", id=case, piece=piece, wall0=tick(t), len0=tick(t+5), len1=tick(t+10),
                 pi_prev=tick(t+60), pi1=tick(t+80), first=1, idle=8)
        t, piece = 1000, 10
        for slab in range(15):
            step = 2 if arm == "d" and slab < 14 else 1
            for i in range(0, 6, step):
                if slab == 0:
                    emit("PACK", id=case, i=i, pack0=tick(t), pack1=tick(t+130))
                    if arm == "d":
                        cmd(15, i, 840, t)
                    t += 140
                prev = 80
                if slab and (i == step or slab in (1, 5, 8, 9, 11) and i == 2*step):
                    # Exercise idle during setup, equal first/subsequent
                    # SP and PI observations, and PI either side of SP.
                    before, done = {11: (30, 100), 12: (30, 70), 13: (80, 100),
                                    16: (10, 40)}.get(piece, (100, 110))
                    if piece == 11:
                        prev = 50
                    emit("PI", id=case, slab=slab, i=i, piece=piece, wall0=tick(t),
                         len0=tick(t+5), len1=tick(t+10), pi_prev=tick(t+before), pi1=tick(t+done),
                         first=1, at_sp=8 if piece == 16 else 1, idle=8)
                    piece += 1
                cmd(slab, i, 1856 if slab == 14 else 2320 if step == 2 else 1816, t, prev)
                t += 160
        emit("CHECK", id=case, words=79872, out_bad=0, carrier_bad=0, panel_bad=0, guard_bad=0,
             act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    emit("END", mode=mode, cases=14, errors=0, restored=1)
    return lines


class ConsecutiveGate(unittest.TestCase):
    def test_panel_and_transfer_schedule(self):
        self.assertEqual(runner.IMAGES[TARGET], (2572288, "932897a46683a8c7c0fa9fc8cf9d9db416228d64eb0dfb4598e864426b45770b"))
        for physical in (False, True):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(("\n".join(receipt(physical))+"\n").encode())
            r = wire.result(TARGET, 0)
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["terminal"], hcg.END if physical else hcg.FALLBACK)
            self.assertEqual(r["warmup_ids"], [0, 1])
            self.assertEqual(r["measured_ids"], list(range(2, 14)))
            self.assertEqual(sum(x["bytes"] for x in r["cuts"]), 1287936)
            self.assertEqual(len(r["rows"]), 6)
            for c in r["cases"]:
                self.assertEqual([len(c[k]) for k in ("packs", "prep", "cmds")],
                                 [6, 0, 90] if c["arm"] == "c" else [3, 3, 48])
                self.assertEqual([x["piece"] for x in c["reads"]+c["pi"]], list(range(29)))
                self.assertEqual([x["i"] for x in c["pi"][:2]], [1, 2] if c["arm"] == "c" else [2, 4])
                self.assertEqual((c["pi"][-1]["slab"], c["pi"][-1]["i"]), (14, 1))
                self.assertEqual([x["imem"] for x in c["cmds"][-6:]], [1856]*6)
                self.assertEqual([x["tail"] for x in c["pi"][:4]], [10, 0, 0, 0])
                self.assertEqual(c["pi"][6]["pi_poll_width"], 30)
            self.assertEqual([r["cases"][0]["pi"][0][k] for k in ("pi1", "pi", "pi_poll_width")], [0, 110, 10])

    def test_bad_boundaries(self):
        raw = "\n".join(receipt())
        for src, dst in (("base=7488240", "base=7488241"), ("paired=4990320", "paired=4990328"),
                         ("panel=5048432", "panel=4981872"), ("dest=6962928", "dest=6962944"),
                         ("bytes=8512", "bytes=8480"), ("warmup=1", "warmup=0"),
                         ("window=16430", "window=16230"), ("reformat=780", "reformat=390"),
                         ("wide=14270", "wide=14269"), ("charged=15230", "charged=16230"),
                         ("full=16230", "full=16231"), ("piece=1,wall0=4294964326", "piece=1,wall0=4294964306"),
                         ("slab=1,i=1,piece=10", "slab=1,i=1,piece=11"),
                         ("slab=14,i=1,piece=28", "slab=13,i=2,piece=28"), ("imem=840", "imem=2320"),
                         ("imem=2320", "imem=1816"), ("imem=1856", "imem=1816"), ("after=3", "after=7"),
                         ("pi1=0,", "pi1=40,"), ("pi_prev=4294967286", "pi_prev=4294967285"),
                         ("first=1,at_sp=1", "first=0,at_sp=1"), ("at_sp=1", "at_sp=0"),
                         ("at_sp=8", "at_sp=1"), ("idle=8", "idle=9"), ("words=79872", "words=26624"),
                         ("dmem_bad=0", "dmem_bad=1"), ("panel_bad=0", "panel_bad=1")):
            self.assertTrue(src in raw, src)
            with self.subTest(src=src), self.assertRaises(ValueError):
                hcg.verify(raw.replace(src, dst, 1).splitlines())
        data = (raw+"\n").encode()
        for bad in (data+data, data[:-1], data.replace(b"HCG,CMD", b"HGS,CMD", 1),
                    data.replace(hcg.END.encode(), hcg.FALLBACK.encode())):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, bad)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.172
