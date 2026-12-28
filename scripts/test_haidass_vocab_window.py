"""HVW page phase, dispatch and first-observation cases without hardware."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
import haidass_vocab_window_log as hvw


TARGET = "haidass-vocab-window"
PIECES = {"o": (0, 1, 2, 2), "d": (1, 2, 2, 2), "g": (1, 1, 2, 2)}


def receipt(physical=True, origin=0):
    lines, emit = packet("HVW")
    mode = "image_c" if physical else "fallback"
    boot, tuned = 0x03071240, 0x000f0028
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="hvw28r1", memory=8388608, schema=1, cases=12)
    emit("PLAN", arms="odggdoodggdo", rows=128, k=512, band=66048, preload=7284912, cart_delta=38666240)
    for layout, sizes in (("old", [27552, 38496, 66048]), ("group", [27552, 53248, 51296])):
        for j, size in enumerate(sizes):
            emit("CUT", mode=layout, piece=j, cart=627808+sum(sizes[:j]), dest=7350960+sum(sizes[:j]), bytes=size)
    for i, arm in enumerate("odggdoodggdo"):
        def tick(n):
            return (origin+i*4000+n) % 2**32

        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=3200, ok=1)
        emit("CASE", id=i, arm=arm, warmup=int(i < 3), wall0=tick(0), wall1=tick(3000), wall=3000)
        for j in range(3):
            t = 1000*j
            emit("PI", id=i, piece=j, begin=tick(t), len0=tick(t+10), len1=tick(t+20),
                 join0=tick(t+800), busy_lo=tick(t+850) if j == 0 else tick(t+800) if j == 2 else 0,
                 idle=tick(t+900), first=(1, 8, 2)[j], last=8)
        for b in range(2):
            w, f = PIECES[arm][2*b:2*b+2]
            t, s = 1000*w + 300*b + 30, 1000*f + 300*b + 230
            emit("W", id=i, band=b, begin=tick(t), queued=tick(t+10), flush=tick(t+15),
                 done=tick(t+110), end=tick(t+120))
            emit("F", id=i, band=b, begin=tick(s), end=tick(s+50))
        emit("CHECK", id=i, dots=4096, scores=256, raw_bad=0, score_bad=0, band_bad=0,
             act_bad=0, guard_bad=0, winner=146, ok=1)
    emit("END", mode=mode, cases=12, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class VocabularyWindow(unittest.TestCase):
    def test_registry_and_transport(self):
        self.assertEqual(runner.IMAGES[TARGET], (770048, "a0bf68b88df11a7b31065b6df63bc8c55b4534835658c720111999b829edc6f3"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("haidass_row_pair_log"), sources.index("haidass_vocab_window_log"))
        self.assertLess(sources.index("haidass_vocab_window_log"), sources.index("q8_capture_log"))
        for physical in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            self.assertEqual(wire.result(TARGET, 0)["timing_usable"], physical)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HVW,FAIL,reason=pi_join\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)

    def test_dispatch_clocks_and_wrap(self):
        for physical in (True, False):
            for origin in (0, -850, -2800, -17100):
                result = hvw.verify(receipt(physical, origin).decode().splitlines())
                self.assertEqual(result["timing_usable"], physical)
                self.assertEqual(result["warmup_ids"], [0, 1, 2])
                self.assertEqual(result["measured_ids"], list(range(3, 12)))
                for c in result["cases"]:
                    self.assertEqual(c["wall"], c["clear"]+sum(p[k] for p in c["pi"]
                                     for k in ("issue", "join", "work", "gaps", "turn")))
                    self.assertEqual([p["saw_busy"] for p in c["pi"]], [True, False, True])
                    self.assertEqual(sum(p["work"] for p in c["pi"]), 340)
                    self.assertEqual(tuple(r["piece"] for pair in zip(c["w"], c["f"]) for r in pair),
                                     PIECES[c["arm"]])

    def test_wrong_phase_dispatch_busy_and_outcome(self):
        raw = receipt()
        for src, dst in ((b"38666240", b"38667264"), (b"cart=627808", b"cart=627824"),
                         (b"bytes=66048", b"bytes=65536"), (b"dest=7431760", b"dest=7417008"),
                         (b"arm=g,warmup=1", b"arm=d,warmup=1"), (b"wall=3000", b"wall=2900"),
                         (b"piece=2,begin=2000", b"piece=2,begin=1900"), (b"first=1,", b"first=5,"),
                         (b"busy_lo=850", b"busy_lo=799"), (b"busy_lo=0", b"busy_lo=1800"),
                         (b"first=8,last=8", b"first=8,last=0"), (b"busy_lo=2800", b"busy_lo=2900"),
                         (b"queued=40", b"queued=45"), (b"begin=1230,end=1280", b"begin=230,end=280"),
                         (b"winner=146", b"winner=145"), (b"score_bad=0", b"score_bad=1"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                hvw.verify(raw.replace(src, dst, 1).decode().splitlines())


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.233
