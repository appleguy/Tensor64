"""Offline HQR stream, one-time pack and SP/PI completion validation."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "haidass-qkv-reuse"


def receipt(physical=True):
    lines, emit = packet("HQR")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    arms = "CDCDDCCDDCCDDC"
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="hqr28r1", memory=8388608, schema=1, cases=14)
    emit("PLAN", arms=arms, rows=4, k=512, outputs=1536, slabs=7, pi_reads=8, bytes=396288,
         act=4306736, sums=4307760, out=4293424, pitch=26880, panel=4981872, base=6962928)
    sizes = (57792, 57792, 37888, 19904, 57792, 57792, 57792, 49536)
    offsets = (1048576, 1106368, 5729280, 5767168, 5787072, 1179648, 1237440, 5844864)
    for piece, n in enumerate(sizes):
        emit("CUT", piece=piece, slab=piece-(piece > 2), cart=hex(0x10000000+offsets[piece]),
             dest=6962928+sum(sizes[:piece]), bytes=n)
    for i, arm in enumerate(arms):
        # Wrap the first Count during the initial slab, after both reads.
        def tick(at):
            return (i*10000-1000+at) % 2**32

        pack = 100 if arm == "D" else 0
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=4200, ok=1)
        emit("CASE", id=i, arm=arm, warmup=int(i < 2), full0=tick(0), pack0=tick(900),
             pack1=tick(900+pack), full1=tick(3000+pack), reformat=pack, charged=2100+pack,
             wall=2050, full=3000+pack)
        for j in range(2):
            r = j*450
            emit("READ", id=i, piece=j, wall0=tick(r), len0=tick(r+10), len1=tick(r+20),
                 pi_prev=tick(r+380), pi1=tick(r+400), first=1, idle=8)
        for j in range(7):
            t = 950+pack+j*300
            active = j < 6
            prev, end = ((120, 140) if j%2 else (220, 240)) if active else (20, 20)
            emit("STAMP", id=i, slab=j, wall0=tick(t), len0=tick(t+10), len1=tick(t+20),
                 setup0=tick(t+25), setup1=tick(t+40), sp0=tick(t+50), issued=tick(t+60),
                 pi_prev=tick(t+prev), pi1=tick(t+end), sp_prev=tick(t+180),
                 sp1=tick(t+200), wall1=tick(t+250))
            imem, requests = ((1816, 200) if pack else (1840, 368)) if active else (1856, 358)
            emit("IO", id=i, slab=j, imem=imem, requests=requests, piece=j+2,
                 wr_len=sizes[j+2]-1 if active else 0, first=int(active), at_sp=int(active),
                 idle=8 if active else 0, before=1, after=3)
        emit("CHECK", id=i, words=6144, out_bad=0, carrier_bad=0, panel_bad=0, guard_bad=0,
             act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    emit("END", mode=mode, cases=14, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Reuse(unittest.TestCase):
    def test_registered_capture(self):
        self.assertEqual(runner.IMAGES[TARGET],
                         (5898240, "2743135e375d564e6a52e05265dc152035e73b97bbab8d27a893017b5baa068c"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("haidass_acc_active_log"), modules.index("haidass_qkv_reuse_log"))
        self.assertLess(modules.index("haidass_qkv_reuse_log"), modules.index("q8_capture_log"))
        for physical in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(result["measured_ids"], list(range(2, 14)))
            self.assertEqual(sum(p["bytes"] for p in result["cuts"]), 396288)
            self.assertEqual(len(result["profiles"]), 14)
            first = result["cases"][0]
            self.assertLess(first["full1"], first["full0"])
            for c in result["cases"]:
                self.assertEqual(c["full"], c["ingress"]+c["charged"])
                self.assertEqual(c["charged"], c["reformat"]+50+c["wall"])
                self.assertEqual([r["pi"] for r in c["reads"]], [400, 400])
                self.assertEqual([s["pi"] for s in c["slabs"]], [240, 140]*3+[0])
                self.assertEqual([s["tail"] for s in c["slabs"]], [40, 0]*3+[0])
                self.assertEqual([s["total"] for s in c["slabs"]], [150]*7)

    def test_corruption_and_wrong_guest(self):
        raw = receipt()
        for src, dst in ((b"hqr28r1", b"hpn28r1"), (b"CDCDDCC", b"CDCDCCD"), (b"arm=C", b"arm=D"),
                         (b"warmup=1", b"warmup=0"), (b"0x10580000", b"0x1057fff0"),
                         (b"dest=7116400", b"dest=7116384"), (b"bytes=19904", b"bytes=37888"),
                         (b"piece=2,slab=2", b"piece=2,slab=3"), (b"window=4200", b"window=3000"),
                         (b"pack1=4294967196", b"pack1=4294967197"), (b"reformat=100", b"reformat=1"),
                         (b"charged=2100", b"charged=2050"), (b"wall=2050", b"wall=2000"),
                         (b"full1=2000", b"full1=1999"), (b"full=3000", b"full=2050"),
                         (b"first=1,idle=8", b"first=0,idle=8"), (b"piece=1,wall0", b"piece=0,wall0"),
                         (b"pi_prev=170,", b"pi_prev=120,"), (b"sp1=150,", b"sp1=100,"),
                         (b"slab=1,wall0=250", b"slab=1,wall0=200"),
                         (b"wr_len=19903", b"wr_len=37887"), (b"piece=8,wr_len=0", b"piece=7,wr_len=1"),
                         (b"at_sp=1", b"at_sp=0"), (b"at_sp=0", b"at_sp=1"), (b"after=3", b"after=1"),
                         (b"requests=200", b"requests=368"), (b"imem=1856", b"imem=1840"),
                         (b"panel_bad=0", b"panel_bad=1"), (b"words=6144", b"words=896"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw + raw, raw[:-1], raw.replace(b"HQR,IO", b"HPN,IO", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HQR,FAIL,reason=layout\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.102
