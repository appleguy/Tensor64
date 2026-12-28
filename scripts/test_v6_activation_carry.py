"""Offline V6AD matched activation and PI order checks."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-activation-carry"


def receipt(physical=True):
    lines, emit = packet("V6AD")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    order = "saassaas"
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6ad28", memory=8388608, schema=1, cases=16)
    emit("PLAN", order=order, shapes="46", pairs=4, warm_pairs=1)
    for i, arm in enumerate(order*2):
        shape, src, n = (4, 0x100c1000, 18944) if i < 8 else (6, 0x10081000, 26880)
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=1400, ok=1)

        # Serial preparation wraps the first raw CP0 Count.
        def tick(at):
            return (3000*i-100+at) % 2**32

        issue, prep, idle = (10, 80, 740) if arm == "a" else (630, 20, 1190)
        emit("CASE", id=i, shape=shape, arm=arm, warm=int(i%8 >= 2), src=hex(src), dst="0x00600040",
             bytes=n, wr_len=n-1, start=tick(0), issue_start=tick(issue), len_end=tick(issue+40),
             prep_start=tick(prep), prep_end=tick(prep+600), join_start=tick(700), idle_end=tick(idle),
             end=tick(idle+35), issue_status=8 if i == 0 else 0, join_status=8 if arm == "a" else 1)
        emit("CHECK", id=i, pi_bad=0, activation_bad=0, dram_bad=0, coefficient_bad=0, guard_bad=0, ok=1)
    emit("END", mode=mode, cases=16, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class ActivationCarry(unittest.TestCase):
    def test_clock_and_shape(self):
        self.assertEqual(runner.IMAGES[TARGET],
                         (819200, "106137c38e3847bb51493b9857a387b33ca899d5364daf2ad33063fcc56e1269"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_value_rsp_log"), modules.index("v6_activation_carry_log"))
        self.assertLess(modules.index("v6_activation_carry_log"), modules.index("q8_capture_log"))
        for physical in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(result["warmup_ids"], [0, 1, 8, 9])
            self.assertEqual(len(result["measured_ids"]), 12)
            cases = result["cases"]
            self.assertLess(cases[0]["end"], cases[0]["start"])
            for c in cases:
                active = c["arm"] == "a"
                self.assertEqual(c["wall"], 775 if active else 1225)
                self.assertEqual(c["lead"], 70 if active else None)
                self.assertEqual(c["len_to_prep"], 30 if active else None)
                self.assertEqual(c["pre_poll"], 20 if active else 30)
                self.assertEqual(c["prep_to_join"], 20 if active else 80)
                self.assertEqual(c["len_to_idle_hi"], 690 if active else 520)
                self.assertEqual(c["join_busy"], not active)
                self.assertEqual(c["wait"], 40 if active else 490)
                self.assertEqual((c["prep"], c["to_len"], c["clear"]), (600, 40, 35))
                self.assertEqual(c["join"], c["wait"]+c["clear"])
                self.assertEqual(c["wall"], c["offsets"]["join_start"]+c["join"])

    def test_rejections(self):
        raw = receipt()
        for src, dst in ((b"v6ad28", b"v6scale27"), (b"saassaas", b"sasasaas"),
                         (b"shape=6", b"shape=4"), (b"arm=a", b"arm=s"), (b"warm=0", b"warm=1"),
                         (b"0x100c1000", b"0x10081000"), (b"0x00600040", b"0x00620040"),
                         (b"wr_len=26879", b"wr_len=26880"), (b"window=1400", b"window=1225"),
                         (b"prep_end=520,", b"prep_end=532,"), (b"len_end=2950,", b"len_end=2980,"),
                         (b"idle_end=1090,", b"idle_end=599,"), (b"end=1125,", b"end=1090,"),
                         (b"issue_status=0", b"issue_status=1"), (b"join_status=1", b"join_status=5"),
                         (b"activation_bad=0", b"activation_bad=1"), (b"dram_bad=0", b"dram_bad=1"),
                         (b"coefficient_bad=0", b"coefficient_bad=1"), (b"guard_bad=0", b"guard_bad=1"),
                         (b"pi_bad=0", b"pi_bad=1"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw + raw, raw[:-1], raw.replace(b"V6AD,CASE", b"V6A,CASE", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6AD,FAIL,reason=profile\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.108
