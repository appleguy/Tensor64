"""Replay synthetic HVP folds, split reads and final-band checks."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
import haidass_vocab_pipeline_log as hvp


TARGET = "haidass-vocab-pipeline"


def receipt(physical=True, origin=0, **audit):
    lines, emit = packet("HVP")
    mode = "image_c" if physical else "fallback"
    boot, tuned = 0x03071240, 0x000f0028
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="hvp28r2", memory=8388608, schema=2, cases=8)
    emit("PLAN", arms="sppsspps", bands=9, ready=10, rows=128, k=512, band=66048, cart_delta=38666240)
    cuts = list(hvp.cuts())
    for p in cuts:
        emit("CUT", **p)
    for i, arm in enumerate("sppsspps"):
        def tick(n):
            return (origin+i*10000+n) % 2**32

        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=9600, ok=1)
        emit("CASE", id=i, arm=arm, warmup=int(i < 2), wall0=tick(0), wall1=tick(9200), wall=9200)
        for j, p in enumerate(cuts):
            t = (p["band"]-1)*1000
            second = bool(j and cuts[j-1]["band"] == p["band"])
            start = t+(222 if second else 110)
            emit("PI", id=i, piece=j, begin=tick(start), len0=tick(start+1), len1=tick(start+2),
                 busy_lo=tick(t+450) if second else 0, idle=tick(t+(470 if second else 220)),
                 first=1 if second else 8, last=8)
        for b in range(9):
            t = b*1000
            f = t+(1250 if arm=="p" and b<8 else 700)
            emit("BAND", id=i, band=b, ready0=tick(t+50), ready1=tick(t+100), submit=tick(t+150),
                 queued=tick(t+180), flush=tick(t+200), wait=tick(t+400), done=tick(t+500),
                 inv=tick(t+600), f0=tick(f), f1=tick(f+100))
        emit("TAIL", id=i, ready0=tick(9100), ready1=tick(9150))
        emit("CHECK", id=i, dots=4096, scores=256, **hvp.GOOD)
    handoff = dict(mode="boot", tuple=boot, pi_before=0, pi_after=0, armed=0, fast=off,
                   trace=0x08000000 if physical else 0, pi_irq_before=0, pi_irq_after=0, ok=1)
    emit("AUDIT_RESTORE", **(handoff | audit))
    emit("AUDIT", bands=9, dots=18432, scores=1152, **hvp.GOOD)
    emit("END", mode=mode, cases=8, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Pipeline(unittest.TestCase):
    def test_verified_lease_and_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (1228800, "e20c1ce08df73407ffe0f62abbc2189d6cffbf6d1b18d9c2715d7510bd8e6f06"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("haidass_row_pair_log"), sources.index("haidass_vocab_pipeline_log"))
        self.assertLess(sources.index("haidass_vocab_pipeline_log"), sources.index("q8_capture_log"))
        for physical in (True, False):
            for origin in (-450, -11250, -79150):
                wire = runner.Wire(None, None, TARGET)
                wire.text.extend(receipt(physical, origin))
                result = wire.result(TARGET, 0)
                self.assertEqual(result["timing_usable"], physical)
                self.assertEqual([len(result["cuts"]), sum(p["bytes"] for p in result["cuts"])], [14, 594432])
                self.assertEqual(result["measured_ids"], list(range(2, 8)))
                for c in result["cases"]:
                    self.assertEqual(c["tail"]["ready"], 50)
                    self.assertEqual(c["bands"][0]["fold"], 100)
                    self.assertEqual(sum(b["wait_ticks"] for b in c["bands"]), 900)
                    self.assertFalse(c["pi"][0]["saw_busy"])
                    self.assertTrue(c["pi"][1]["saw_busy"])

    def test_boot_state_is_separate_from_timed_profile(self):
        for physical in (True, False):
            raw = receipt(physical, pi_before=16, pi_after=32, pi_irq_before=1, pi_irq_after=1,
                          fast=0x5b000123 if physical else 0, trace=0x08004567 if physical else 0)
            r = runner.logs.verify(TARGET, raw)
            self.assertEqual(r["audit_restore"]["tuple"], r["image"]["boot"])
            self.assertEqual(r["audit_restore"]["pi_irq_after"], 1)
            self.assertEqual(r["timing_usable"], physical)
            for diff in (dict(mode="image_c"), dict(tuple=0xf0028), dict(pi_before=1), dict(pi_after=8),
                         dict(armed=1), dict(pi_irq_before=1), dict(pi_irq_before=2, pi_irq_after=2),
                         dict(ok=0), dict(fast=0x5b060000 if physical else 1),
                         dict(trace=0x88000000 if physical else 1)):
                with self.subTest(physical=physical, diff=diff), self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, receipt(physical, **diff))

    def test_reject_old_build_schema_and_missing_handoff(self):
        raw = receipt()
        missing = b"".join(s for s in raw.splitlines(keepends=True) if not s.startswith(b"HVP,AUDIT_RESTORE,"))
        for bad in (missing, raw.replace(b"hvp28r2", b"hvp28r1"), raw.replace(b"schema=2", b"schema=1"),
                    missing.replace(b"hvp28r2", b"hvp28r1").replace(b"schema=2", b"schema=1")):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, bad)

    def test_reject_wrong_lifetime_order_and_missing_audit(self):
        raw = receipt()
        for src, dst in ((b"piece=13,band=9", b"piece=13,band=8"),
                         (b"dest=7227120", b"dest=7227136"), (b"bytes=66048", b"bytes=65536"),
                         (b"wall=9200", b"wall=9199"), (b"idle=220", b"idle=190"),
                         (b"busy_lo=450", b"busy_lo=490"), (b"begin=1110", b"begin=1010"),
                         (b"first=8,last=8", b"first=8,last=0"), (b"f0=700", b"f0=551"),
                         (b"f1=11350", b"f1=11405"), (b"f1=18800", b"f1=19105"),
                         (b"ready1=9150", b"ready1=9210"), (b"idle=8470", b"idle=9160"),
                         (b"winner=1138", b"winner=146"), (b"guard_bad=0", b"guard_bad=1"),
                         (b"AUDIT,bands=9", b"AUDIT,bands=8"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HVP,FAIL,reason=ring_release\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.241
# HVP schema 2 · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.249
