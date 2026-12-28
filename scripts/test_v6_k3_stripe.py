"""CPU-only checks for the three V6KV checkpoint paths."""
import unittest

from scripts.test_q8_capture import runner
from scripts.test_v6_paired_runs import packet


TARGET = "v6-k3-stripe"
ARMS = "cpllpcpcllcp"


def receipt(physical=True, busy=False):
    rows, emit = packet("V6KV")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6kvs28", memory=8388608, schema=1, cases=12)
    emit("PLAN", arms=ARMS, rows=64, cols=768, seam=32, k_bytes=28416, v_bytes=52224)
    for name, src, dst, size in (
            ("k2", 0x100c1200, 0x27df00, 28416), ("k3", 0x100c8100, 0x477f00, 28416),
            ("v0", 0x100cf000, 0x641f00, 52224), ("v1h", 0x100e0000, 0x654300, 34816),
            ("v1l", 0x100dbc00, 0x64ff00, 17408)):
        emit("GEOM", part=name, src=hex(src), dst=hex(dst), bytes=size, wr_len=size-1)
    for i, arm in enumerate(ARMS):
        # Row 32 of case 1 straddles a genuine Count zero.
        def tick(x):
            return ((i-1)*10000 - 500 + x) % 2**32

        probe = (1 if busy else 8) if arm != "c" else 0
        hit = int(arm != "c" and not busy)
        k3, vh, vl = 100, 200, 1400
        single = arm == "p" and hit
        second = arm == "l" and hit
        if arm == "p":
            k3, vh = (580, 550) if hit else (1080, 1050)
        if second:
            vl = 550
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=1980, ok=1)
        emit("CASE", id=i, arm=arm, start=tick(0), seam_lo=tick(500), seam_hi=tick(510),
             seam_status=probe, hit=hit, k2_lo=tick(30), k2_hi=tick(50), k3_lo=tick(k3), k3_hi=tick(k3+80),
             v_first_lo=tick(250), v_first_hi=tick(490), v_last_lo=tick(700), v_last_hi=tick(990),
             ready=tick(1750), end=tick(1760))
        for part, start, join, flags in (
                ("k3", 10, (500 if hit else 1000) if arm == "p" else 60, 8 if single else 1),
                ("v1h", vh, 500 if second else 1200, 8),
                ("v1l", vl, 1600, 8 if second else 1)):
            emit("PI", id=i, part=part, issue=tick(start), len=tick(start+10),
                 join=tick(join), idle=tick(join+20), end=tick(join+30), status=flags)
        emit("CHECK", id=i, kraw_bad=0, kout_bad=0, vout_bad=0, bytes_bad=0, guard_bad=0, dmem_bad=0, ok=1)
    emit("END", mode=mode, cases=12, errors=0, restored=1)
    return ("\n".join(rows)+"\n").encode()


def decode(raw, target=TARGET):
    wire = runner.Wire(None, None, target)
    wire.text.extend(raw)
    return wire.result(target, 0)


class K3Stripe(unittest.TestCase):
    def test_relocated_loop_preserves_protocol_but_not_identity(self):
        for mode in (True, False):
            old = receipt(mode)
            new = old.replace(b"V6KV,", b"V6KC,").replace(b"v6kvs28", b"v6kvc28")
            self.assertEqual(decode(new, "v6-k3-color")["cases"], decode(old)["cases"])
            for data, target in ((old, "v6-k3-color"), (new, TARGET),
                                 (new.replace(b"v6kvc28", b"v6kvs28"), "v6-k3-color"),
                                 (new.replace(b"V6KC,PI,", b"V6KV,PI,", 1), "v6-k3-color")):
                with self.assertRaises(ValueError):
                    decode(data, target)

    def test_joint_fallback_and_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (966656, "b6dffa2756d7d719f147a7f7bc3a1e63cde8321c84bb3c03e7cb0b5720b0998d"))
        for physical in (True, False):
            for busy in (False, True):
                data = decode(receipt(physical, busy))
                self.assertIs(data["timing_usable"], physical)
                self.assertEqual(data["warmup_ids"], [0, 1, 2])
                self.assertEqual(len(data["measured_ids"]), 9)
                self.assertEqual(data["cases"][1]["seam_lo"], 0)
                self.assertEqual([c["hit"] for c in data["cases"]], [int(a != "c" and not busy) for a in ARMS])
                self.assertEqual([c["total"] for c in data["cases"]], [1760]*12)
                self.assertEqual(data["geometry"]["v1h"]["dst"]-data["geometry"]["v1l"]["dst"], 17408)

    def test_provenance_and_phases(self):
        raw = receipt()
        for key, change in (
                (b"v6kvs28", b"v6kvs29"), (b"cpllpc", b"pcllpc"), (b"seam=32", b"seam=48"),
                (b"dst=0x654300", b"dst=0x64ff00"), (b"0x100dbc00", b"0x100dbc40"),
                (b"wr_len=17407", b"wr_len=17408"), (b"arm=p", b"arm=c"),
                (b"part=v1l,issue", b"part=v1h,issue"), (b"hit=1", b"hit=0"),
                (b"seam_status=8", b"seam_status=12"), (b"join=0,", b"join=11,"),
                (b"join=0,idle=20,end=30,status=8", b"join=0,idle=20,end=30,status=0"),
                (b"k3_lo=80,", b"k3_lo=10,"), (b"issue=50,", b"issue=23,"),
                (b"ready=1250,", b"ready=1100,"), (b"window=1980", b"window=1600"),
                (b"restored=50795072", b"restored=0"), (b"kraw_bad=0", b"kraw_bad=1"),
                (b"kout_bad=0", b"kout_bad=1"), (b"vout_bad=0", b"vout_bad=1"),
                (b"bytes_bad=0", b"bytes_bad=1"), (b"dmem_bad=0", b"dmem_bad=1"),
                (b"guard_bad=0", b"guard_bad=1"), (b"errors=0", b"errors=1")):
            with self.subTest(key=key):
                self.assertIn(key, raw)
                with self.assertRaises(ValueError):
                    decode(raw.replace(key, change, 1))

    def test_checkpoint_still_busy(self):
        raw = receipt(busy=True)
        with self.assertRaises(ValueError):
            decode(raw.replace(b"seam_status=1,hit=0", b"seam_status=1,hit=1", 1))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.193
