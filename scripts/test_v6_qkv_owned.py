"""Exercise V6QO stale-tag seeds, claim coverage and grouped return without hardware."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
from scripts.test_v6_qkv_train import diagnostic


TARGET = "v6-qkv-owned"


def receipt(physical=True, origin=-100):
    lines, emit = packet("V6QO")

    def tick(n):
        return (origin+n) % 2**32

    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6qo28", memory=8388608, schema=1, cases=10)
    emit("PLAN", arms="frrfrffrfr", diag_first=8, layer=3, live=34, qk=16, v=4, groups=8, lens=24, bytes=611328)
    emit("LEASE", start=tick(0), land_end=tick(100), scratch_end=tick(120), land_lines=14872, scratch_lines=1536)
    emit("PREFLIGHT", raw_words=384, raw_bad=0, guard_bad=0, ok=1)
    for i, arm in enumerate("frrfrffrfr"):
        full = arm == "f"
        t = 1000+i*40000
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=31000, ok=1)
        emit("PRE", id=i, seed=int(i >= 4), q_lo=tick(t+200), q_hi=tick(t+220), v_lo=tick(t),
             v_hi=tick(t+180 if full else t+50), pi_lo=tick(t+230), pi_hi=tick(t+890),
             q_status=1, v_status=8, q_lines=48, v_lines=3264 if full else 512)
        emit("CASE", id=i, arm=arm, diag=int(i>=8), start=tick(t+900), end=tick(t+30900),
             lens=24, bytes=611328, qk_mask=65535, v_mask=15, o_ready=1, out_ready=1,
             weight_lines=10560 if full else 0)
        if i >= 8:
            diagnostic(emit, i, "t", tick(t+900), (0, 0))
        emit("CHECK", id=i, raw_bad=0, qk_bad=0, v_bad=0, bytes_bad=0, guard_bad=0,
             dmem_bad=0, o_meta_bad=0, ok=1)
    emit("END", mode=mode, cases=10, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Owned(unittest.TestCase):
    def test_grouped_preload_and_clock_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (1359872, "7d0be84a70549c9639986d77257d1ad7aa15bbd6b372d7aab5c92c43c2b3a7ed"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("v6_qkv_train_log"), sources.index("v6_qkv_owned_log"))
        self.assertLess(sources.index("v6_qkv_owned_log"), sources.index("q8_capture_log"))
        for physical in (True, False):
            for origin in (-100, -1200, -324500):
                wire = runner.Wire(None, None, TARGET)
                wire.text.extend(receipt(physical, origin))
                r = wire.result(TARGET, 0)
                self.assertEqual(r["timing_usable"], physical)
                self.assertEqual(r["measured_ids"], list(range(8)))
                self.assertEqual(r["diagnostic_ids"], [8, 9])
                self.assertEqual([r["lease"][k] for k in ("land", "scratch", "total")], [100, 20, 120])
                for c in r["cases"]:
                    x = c["pre"]
                    self.assertEqual(x["maintenance"], 200 if c["arm"] == "f" else 70)
                    self.assertEqual(x["pi"], 660)
                    self.assertEqual(x["total"], x["maintenance"]+x["gaps"]+x["pi"])
                    self.assertEqual(x["to_case"], 10)
                    self.assertEqual(c["total"], 30000)
                    self.assertEqual(len(c["pi"]), 24 if c["diag"] else 0)

    def test_inconsistent_lease_pre_join_and_result(self):
        raw = receipt()
        for src, dst in ((b"v6qo28", b"v6qt28"), (b"frrf", b"rfrf"),
                         (b"land_lines=14872", b"land_lines=14871"),
                         (b"scratch_lines=1536", b"scratch_lines=1535"), (b"land_end=0", b"land_end=20"),
                         (b"raw_words=384", b"raw_words=6144"), (b"PRE,id=4,seed=1", b"PRE,id=4,seed=0"),
                         (b"v_hi=1080", b"v_hi=1101"), (b"q_hi=1120", b"q_hi=1131"),
                         (b"pi_hi=1790", b"pi_hi=1800"), (b"q_status=1", b"q_status=5"),
                         (b"v_lines=512", b"v_lines=3264"), (b"weight_lines=10560", b"weight_lines=10512"),
                         (b"weight_lines=0", b"weight_lines=48"), (b"out_ready=1", b"out_ready=0"),
                         (b"o_meta_bad=0", b"o_meta_bad=1"), (b"ready=0", b"ready=1"),
                         (b"PI,id=9,seq=1,", b"PI,id=9,seq=2,"), (b"V6QO,QK", b"V6QTS,QK"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6QO,FAIL,reason=preflight\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.231
