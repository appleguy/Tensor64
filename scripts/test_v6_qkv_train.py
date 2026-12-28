"""Offline checks for V6QT cuts, ordered return, lean cases and PI checkpoints."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
import v6_qkv_train_log as qt


TARGET = "v6-qkv-train"
SCHEDULED = "v6-qkv-train-scheduled"


def diagnostic(emit, i, arm, start, hits):
    def tick(t):
        return (start+t) % 2**32

    qk, v = [], []
    for d in qt.geometry(arm):
        n = d["seq"]
        t = 1000*(n+1)
        if arm == "t":
            # Consume Q0 after V1-high, then each Q/K at its last piece.
            if n == 0 or (d["band"] < 16 and d["ready"]):
                qk.append((t+700, t+800))
            if n % 6 == 5:
                v.append((t-4800, t+900, 1200))
        elif n < 18:
            if n not in (4, 10, 15):
                qk.append((t+200, t+300))
            if n == 17:
                qk.append((t+700, t+800))
        elif n in (18, 20, 21, 23):
            hit = hits[0] if n == 18 else hits[1] if n == 21 else False
            v.append((t+200, t+1300 if hit else t+300, 350 if hit else 50))
        ready = d.pop("ready")
        emit("PI", id=i, **d, open=tick(t), len=tick(t+100), join=tick(t+400),
             idle=tick(t+500), clear=tick(t+600), status=1 if n<18 else 8, ready=ready)
    for b, (lo, hi) in enumerate(qk):
        emit("QK", id=i, band=b, lo=tick(lo), hi=tick(hi))
    for b, (lo, hi, work) in enumerate(v, 16):
        emit("V", id=i, band=b, lo=tick(lo), hi=tick(hi), work=work)


def receipt(physical=True, hits=(1, 0), scheduled=False):
    lines, emit = packet("V6QTS" if scheduled else "V6QT")
    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    arms = "llllllllttttttttlltt" if scheduled else "lttltlltlt"
    diag = 16 if scheduled else 8
    extra = {"impls": "bssbsbbsbssbsbbsbsbs"} if scheduled else {}
    emit("BOOT", build="v6qts28" if scheduled else "v6qt28", memory=8388608, schema=1, cases=len(arms))
    emit("PLAN", arms=arms, **extra, diag_first=diag, layer=3, live=34, qk=16, v=4, groups=8, lens=24, bytes=611328)
    for i, arm in enumerate(arms):
        start = ((i-diag)*50000-12000) % 2**32
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=31000, ok=1)
        impl = {"impl": extra["impls"][i]} if scheduled else {}
        current = hits[::-1] if impl.get("impl") == "s" else hits
        a, b = current if arm == "l" else (0, 0)
        emit("CASE", id=i, arm=arm, **impl, diag=int(i>=diag), start=start, end=(start+30000) % 2**32, lens=24,
             bytes=611328, qk_mask="0xffff", v_mask=15, o_ready=1, v1_hit=a, v3_hit=b)
        if i >= diag:
            diagnostic(emit, i, arm, start, current)
        emit("CHECK", id=i, raw_bad=0, qk_bad=0, v_bad=0, bytes_bad=0, guard_bad=0, dmem_bad=0, ok=1)
    emit("END", mode=mode, cases=len(arms), errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Train(unittest.TestCase):
    def test_layout(self):
        control, train = list(qt.geometry("l")), list(qt.geometry("t"))
        self.assertEqual(sum(x["bytes"] for x in train), 611328)
        self.assertEqual(sorted(x["src"] for x in control), sorted(x["src"] for x in train))
        self.assertEqual([(d["band"], d["off"], d["bytes"]) for d in train if not d["ready"]],
                         [(17, 17408, 34816), (4, 0, 17408), (19, 0, 44032), (9, 6400, 22016), (13, 0, 23808)])
        self.assertEqual((train[0]["src"], train[0]["dst"]), (0x10120000, 0x654300))
        self.assertEqual((train[23]["src"], train[23]["dst"]), (0x10142000, 0x28ab80))
        self.assertEqual((train[1]["dst"], control[0]["dst"]), (0x28ab80, 0x64ff00))
        for x in control+train:
            self.assertLessEqual(x["src"] % 131072+x["bytes"], 131072)

    def test_schedules_and_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            1359872, "492df3f2fefc1cca837201069f13a3dcf7c6e3aedd47d32752dbcec4166dfbf2"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("v6_k3_stripe_log"), sources.index("v6_qkv_train_log"))
        self.assertLess(sources.index("v6_qkv_train_log"), sources.index("q8_capture_log"))
        for physical in (False, True):
            for hits in ((0, 0), (1, 0), (0, 1), (1, 1)):
                wire = runner.Wire(None, None, TARGET)
                wire.text.extend(receipt(physical, hits))
                r = wire.result(TARGET, 0)
                self.assertEqual(r["timing_usable"], physical)
                self.assertEqual(r["measured_ids"], list(range(8)))
                self.assertEqual(r["diagnostic_ids"], [8, 9])
                self.assertEqual([x["total"] for x in r["cases"]], [30000]*10)
                self.assertEqual([len(x["pi"]) for x in r["cases"]], [0]*8+[24, 24])

    def test_scheduled_and_controls(self):
        self.assertEqual(runner.IMAGES[SCHEDULED], (
            1359872, "7d67fa8c1249c91dc6dd568244c916f78d73def7404fc8b5462ffe3e76963aec"))
        for physical in (True, False):
            raw = receipt(physical, scheduled=True)
            self.assertEqual(len(raw.splitlines()), 240)
            wire = runner.Wire(None, None, SCHEDULED)
            wire.text.extend(raw)
            r = wire.result(SCHEDULED, 0)
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["measured_ids"], list(range(16)))
            self.assertEqual(r["diagnostic_ids"], [16, 17, 18, 19])
            self.assertEqual([c["arm"]+c["impl"] for c in r["cases"][16:]], ["lb", "ls", "tb", "ts"])
            self.assertEqual([(c["v1_hit"], c["v3_hit"]) for c in r["cases"][16:18]], [(1, 0), (0, 1)])
            self.assertEqual([len(c["pi"]) for c in r["cases"]], [0]*16 + [24]*4)
            self.assertEqual([c["total"] for c in r["cases"]], [30000]*20)
        with self.assertRaises(ValueError):
            runner.logs.verify(TARGET, raw)
        with self.assertRaises(ValueError):
            runner.logs.verify(SCHEDULED, receipt())

    def test_scheduled_invalid(self):
        raw = receipt(scheduled=True)
        for src, dst in ((b"v6qts28", b"v6qt28"), (b"impls=bssb", b"impls=sbsb"),
                         (b"diag_first=16", b"diag_first=8"), (b"arm=l,impl=s", b"arm=l,impl=b"),
                         (b"arm=t,impl=s", b"arm=l,impl=s"), (b"v_mask=15", b"v_mask=14"),
                         (b"V6QTS,PI", b"V6QT,PI"), (b"PI,id=19,seq=5", b"PI,id=19,seq=4"),
                         (b"V6QTS,QK,id=18", b"V6QTS,QK,id=17"), (b"work=350", b"work=450"),
                         (b"v_bad=0", b"v_bad=1"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(SCHEDULED, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, SCHEDULED)
        wire.text.extend(b"V6QTS,FAIL,reason=oracle\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(SCHEDULED, 0)

    def test_invalid(self):
        raw = receipt()
        for src, dst in ((b"v6qt28", b"v6kvc28"), (b"layer=3", b"layer=4"),
                         (b"diag_first=8", b"diag_first=7"), (b"diag=0", b"diag=1"),
                         (b"qk_mask=0xffff", b"qk_mask=0xfffe"), (b"o_ready=1", b"o_ready=0"),
                         (b"v1_hit=1", b"v1_hit=2"), (b"ready=0", b"ready=1"),
                         (b"wr=28415", b"wr=28416"), (b"status=1", b"status=4"),
                         (b"status=8", b"status=1"), (b"off=6400", b"off=0"),
                         (b"PI,id=9,seq=1,", b"PI,id=9,seq=2,"),
                         (b"QK,id=9,band=0,lo=39700", b"QK,id=9,band=0,lo=39500"),
                         (b"work=350", b"work=410"), (b"work=1200", b"work=1700"),
                         (b"raw_bad=0", b"raw_bad=1"),
                         (b"window=31000", b"window=30000"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6QT,FAIL,reason=oracle\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.216
# V6QTS · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.225
