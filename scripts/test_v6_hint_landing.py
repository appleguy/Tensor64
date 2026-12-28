"""V6HL cold hint, live Count rollover and serial versus late PI observation."""
import unittest

from scripts.test_q8_capture import runner
from scripts.test_v6_paired_runs import packet


TARGET = "v6-hint-landing"


def receipt(physical=True):
    lines, emit = packet("V6HL")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6hl28", memory=8388608, schema=1, cases=18)
    emit("PLAN", shape="v/u/q", arms="isoosi", rows=24, cols=768, k=8, code_bytes=352)
    emit("LAND", shape="v", bytes=52224, cart="0x10081000", dram="0x00641f00")
    emit("LAND", shape="u", bytes=25600, cart="0x10087800", dram="0x00648700")
    emit("LAND", shape="q", bytes=28416, cart="0x100a1000", dram="0x00641f00")
    for i, arm in enumerate("isoosi"*3):
        def tick(x):
            # In serial case 1 both the first join and the last busy
            # sample are at Count zero. That is a genuine timestamp.
            return ((i-1)*10000 - 40 + x) % 2**32

        group = i//6
        size = (52224, 25600, 28416)[group] if arm != "i" else 0
        hint = dict(i=10, s=90, o=30)[arm]
        lo = 40 if arm == "s" else hint+240
        polls = (1, 2, 1, 3, 3, 1)[i%6]
        hi = lo+(10 if polls == 1 else 30)
        wall = max(hint+230, hi)+10
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=550, ok=1)
        emit("CASE", id=i, shape="vuq"[group], arm=arm, first=int(i == 0), bytes=size, wall=wall)
        emit("STAMP", id=i, start=tick(0), len_lo=tick(10) if size else 0, len_hi=tick(20) if size else 0,
             hint_start=tick(hint), act_end=tick(hint+20), setup_end=tick(hint+50), work_end=tick(hint+170),
             drain_end=tick(hint+210), rank_end=tick(hint+230), end=tick(wall))
        emit("PI", id=i, join_lo=tick(lo), join_hi=tick(hi), first=1 if polls > 1 else 8, final=8,
             polls=polls, busy_lo=tick(lo+(polls-2)*10) if polls > 1 else 0, idle_hi=tick(hi))
        emit("CHECK", id=i, rank="0/15/8/3/1/23/21/17", act_bad=0, partial_bad=0, dot_bad=0,
             score_bad=0, rank_bad=0, guard_bad=0, pi_bad=0, pi_guard=0, ok=1)
    emit("END", mode=mode, cases=18, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Landing(unittest.TestCase):
    def test_stage_closure(self):
        self.assertEqual(runner.IMAGES[TARGET], (704512, "573b694c0ad1b5aa460d39bcc94977fa3d4b1c39d8e15d09c9f20e96b1509d02"))
        for physical in (False, True):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], physical)
            cases = result["cases"]
            self.assertEqual(len(cases), 18)
            self.assertEqual(cases[1]["pi"]["busy_lo"], 0)
            self.assertTrue(cases[1]["join_busy"])
            self.assertFalse(cases[2]["join_busy"])
            self.assertTrue(cases[3]["join_busy"])
            self.assertEqual([c["pi_lower"] for c in cases[:4]], [0, 20, 0, 260])
            self.assertEqual([c["pi_upper"] for c in cases[:4]], [0, 60, 270, 290])
            for c in cases:
                self.assertEqual([c[k] for k in ("act", "setup", "work", "drain", "rank_count")], [20, 30, 120, 40, 20])
                self.assertEqual(c["hint"], 230)
                self.assertEqual(c["wall"], sum(c[k] for k in ("issue", "pre_hint", "hint", "pre_join", "join", "clear")))
                self.assertEqual(c["issue"], 20 if c["bytes"] else 0)

    def test_rejections(self):
        raw = receipt()
        for src, dst in ((b"build=v6hl28", b"build=v6hint28"), (b"shape=v/u/q", b"shape=q/u/v"),
                         (b"code_bytes=352", b"code_bytes=384"), (b"0x10087800", b"0x10081000"),
                         (b"0x00648700", b"0x00641f00"), (b"28416", b"25600"),
                         (b"arm=s,first=0", b"arm=o,first=0"), (b"arm=i,first=1", b"arm=i,first=0"),
                         (b"bytes=0,wall=", b"bytes=52224,wall="), (b"wall=330", b"wall=320"),
                         (b"len_lo=0", b"len_lo=1"), (b"join_lo=0,join_hi=30", b"join_lo=10,join_hi=30"),
                         (b"hint_start=50", b"hint_start=20"), (b"act_end=70", b"act_end=50"),
                         (b"rank_end=280", b"rank_end=300"), (b"polls=2,", b"polls=3,"),
                         (b"first=8,final=8", b"first=1,final=8"), (b"polls=1,busy_lo=0", b"polls=1,busy_lo=3"),
                         (b"first=1,final=8", b"first=5,final=8"), (b"final=8", b"final=9"),
                         (b"idle_hi=30\n", b"idle_hi=40\n"), (b"window=550", b"window=240"),
                         (b"rank=0/15", b"rank=15/0"), (b"partial_bad=0", b"partial_bad=1"),
                         (b"pi_bad=0", b"pi_bad=1"), (b"pi_guard=0", b"pi_guard=1"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw+raw, raw[:-1], raw.replace(b"V6HL,STAMP", b"V6J,STAMP", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6HL,FAIL,reason=setup\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.139
