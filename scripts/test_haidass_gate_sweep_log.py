"""HGS ingress, panel preparation, ring reuse and joint command tests."""
import unittest

from scripts.test_q8_capture import runner
from scripts.test_v6_paired_runs import packet
import haidass_gate_sweep_log as hgs


TARGET = "haidass-gate-sweep"


def receipt(physical=True):
    lines, emit = packet("HGS")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="hgs28r1", memory=8388608, schema=1, cases=14)
    emit("PLAN", **hgs.PLAN)
    for piece, (src, cart, dst, size) in enumerate(hgs.CUTS):
        emit("CUT", piece=piece, original=src, cart=cart, dest=dst, bytes=size)
    for i, arm in enumerate("cdcddccddccddc"):
        def tick(t):
            return (i*10000-1900+t) % 2**32

        def cmd(n, j, imem, t):
            emit("CMD", id=i, slab=n, i=j, imem=imem, setup0=tick(t), setup1=tick(t+10),
                 sp0=tick(t+20), issued=tick(t+30), sp_prev=tick(t+60), sp1=tick(t+80),
                 end=tick(t+100), before=1, after=3)

        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=7300, ok=1)
        emit("CASE", id=i, arm=arm, warmup=int(i < 2), full0=tick(0), pack0=tick(1080),
             pack1=tick(1240), full1=tick(7190), reformat=160, charged=6110, wall=5890, full=7190)
        for piece, t in zip(hgs.SERIAL, (*range(0, 1000, 100), 2000, 3600, 4800, 5200, 6000, 6800)):
            emit("READ", id=i, piece=piece, wall0=tick(t), len0=tick(t+5), len1=tick(t+10),
                 pi_prev=tick(t+60), pi1=tick(t+80), first=1, idle=8)
        if arm == "d":
            cmd(15, 0, 840, 1100)
        for n, piece in enumerate(hgs.NEIGHBOR):
            t = 1300+n*400
            active = int(piece != 29)
            # C first samples PI idle during command 1. D samples it after SP.
            done = (200 if arm == "c" else 130) if active else 10
            emit("SLAB", id=i, slab=n, piece=piece, wall0=tick(t), len0=tick(t+5), len1=tick(t+10),
                 pi_prev=tick(t+(120 if active else 10)), pi1=tick(t+done), wall1=tick(t+290),
                 first=active, at_sp=active, idle=8)
            if n == 14 or arm == "c":
                for j in (0, 1):
                    cmd(n, j, 1856 if n == 14 else 1816, t+40+120*j)
            else:
                cmd(n, 0, 2320, t+40)
        emit("CHECK", id=i, words=26624, out_bad=0, carrier_bad=0, panel_bad=0, guard_bad=0,
             act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    emit("END", mode=mode, cases=14, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class GateSweep(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(runner.IMAGES[TARGET], (2572288, "6392d21170591324ba8ebbc2188f59c5c613ff57ab7a578f3849c7e5dc9d9c6e"))
        for physical in (False, True):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            r = wire.result(TARGET, 0)
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["warmup_ids"], [0, 1])
            self.assertEqual(r["measured_ids"], list(range(2, 14)))
            self.assertEqual(sum(c["bytes"] for c in r["cuts"]), 1287936)
            c, d = r["cases"][:2]
            self.assertIsNone(c["prep"])
            self.assertEqual(d["prep"]["imem"], 840)
            self.assertEqual([c["slabs"][1][k] for k in ("pi1", "pi", "pi_poll_width", "tail")], [0, 200, 80, 0])
            self.assertEqual(d["slabs"][1]["tail"], 10)
            for row in (c, d):
                self.assertEqual([x["imem"] for x in row["slabs"][-1]["cmds"]], [1856, 1856])
                self.assertEqual(len(row["reads"])+sum(x["active"] for x in row["slabs"]), 29)

    def test_rejected(self):
        raw = receipt()
        for src, dst in ((b"dest=6962928", b"dest=6962944"), (b"bytes=53664", b"bytes=57792"),
                         (b"READ,id=0,piece=11,wall0=100", b"READ,id=0,piece=11,wall0=80"),
                         (b"slab=1,piece=10", b"slab=1,piece=11"), (b"first=1,at_sp=1", b"first=1,at_sp=0"),
                         (b"pi1=0,", b"pi1=4294967246,"), (b"imem=840", b"imem=1816"),
                         (b"imem=1856", b"imem=2320"), (b"imem=2320", b"imem=1816"),
                         (b"setup0=9200", b"setup0=9170"), (b"charged=6110", b"charged=6030"),
                         (b"wall=5890", b"wall=5900"), (b"window=7300", b"window=7189"),
                         (b"after=3", b"after=7"), (b"words=26624", b"words=1792"),
                         (b"panel_bad=0", b"panel_bad=1"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for bad in (raw+raw, raw[:-1], raw.replace(b"HGS,CMD", b"HRA,CMD", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, bad)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.151
