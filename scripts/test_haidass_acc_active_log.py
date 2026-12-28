"""HAP joint poll receipts, including both orders, simultaneous observations and Count wrap."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet

TARGET = "haidass-acc-active"


def receipt(image_c=True):
    lines, emit = packet("HAP")
    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if image_c else "fallback"
    on, off = (0x5b060000, 0x5b000000) if image_c else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if image_c else 0, ok=1)
    emit("BOOT", build="hap28r1", memory=8388608, schema=1, cases=20)
    order = "aAbBaABbAbaBbBAaBabA"
    emit("PLAN", arms=order, rows=4, outputs=224, k=512, cart="0x1010e1c0", dram=6962928, next=7020720,
         act=7507952, sums=7508976, out=7494640, pitch=26880, bytes=57792, sp_bytes=90176, requests=417)
    for i, code in enumerate(order):
        arm, active = code.lower(), int(code.isupper())
        pi1 = (120100, 51000, 120000, 120050)[i % 4] if active else 50
        sp1 = 120000
        wall = max(pi1, sp1)+15
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if image_c else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=wall+200, ok=1)
        emit("CASE", id=i, arm=arm, active=active, warmup=int(i < 4), imem=1616 if arm=="a" else 1856,
             setup=800, pi=pi1 if active else 0, submit=30, wait=119020, total=119050,
             tail=max(0, pi1-sp1), wall=wall)
        # First active sample wraps between the two completions.
        t = 200000*(i-1)-80000
        stamps = dict(wall0=0, len0=40, len1=50, setup0=90, setup1=890, sp0=950, issued=980,
                      pi_prev=pi1-50 if active else pi1, pi1=pi1, sp_prev=sp1-50, sp1=sp1, wall1=wall)
        emit("STAMP", id=i, **{k: (t+v) % 2**32 for k, v in stamps.items()})
        emit("IO", id=i, wr_len=57791*active, first=active, at_sp=active, idle=8*active, before=3 if i else 1, after=3)
        emit("CHECK", id=i, words=896, out_bad=0, carrier_bad=0, pi_bad=0,
             guard_bad=0, act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    emit("END", mode=mode, cases=20, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Active(unittest.TestCase):
    def test_joint_polls_and_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            1179648, "0f4a811e83796a1869bd91c348c14f86d2ed5f91ad77a89139d83e07063ef583"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_value_rsp_log"), modules.index("haidass_acc_active_log"))
        self.assertLess(modules.index("haidass_acc_active_log"), modules.index("q8_capture_log"))
        for image_c in (True, False):
            raw = receipt(image_c)
            result = runner.logs.verify(TARGET, raw)
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(raw.replace(b"\n", b"\r\n\0").rstrip(b"\0"))
            self.assertEqual(wire.result(TARGET, 0), result)
            self.assertEqual(result["timing_usable"], image_c)
            self.assertEqual(result["warmup_ids"], list(range(4)))
            self.assertEqual(result["measured_ids"], list(range(4, 20)))
            self.assertEqual(len(result["profiles"]), 20)
            cases = result["cases"]
            self.assertEqual([cases[i]["tail"] for i in (0, 1, 3, 6)], [0, 0, 50, 0])
            self.assertEqual(cases[1]["stamp"]["sp1"], 40000)
            self.assertEqual(cases[1]["pi"], 51000)
            for j in range(4, 20, 4):
                self.assertEqual({(c["arm"], c["active"]) for c in cases[j:j+4]},
                                 {("a", 0), ("a", 1), ("b", 0), ("b", 1)})

    def test_impossible_busy_samples(self):
        # Keeping durations untouched, change only the previous-poll
        # observation in the four possible combinations.
        raw = receipt()
        for i, key, replacement in ((0, "pi_prev", 49), (1, "sp_prev", 50000), (3, "pi_prev", 119999),
                                    (6, "sp_prev", 119975), (1, "pi_prev", 979)):
            with self.subTest(i=i, key=key):
                lines = raw.decode().splitlines()
                index = next(j for j, s in enumerate(lines) if s.startswith(f"HAP,STAMP,id={i},"))
                parts = lines[index].split(",")
                origin = int(parts[3].split("=")[1])
                lines[index] = ",".join(f"{key}={(origin+replacement)%2**32}" if s.startswith(key+"=") else s
                                        for s in parts)
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, ("\n".join(lines)+"\n").encode())

    def test_no_previous_busy_poll(self):
        # Completion on the first joint sample keeps the issued timestamp.
        raw = receipt().replace(b"first=1,at_sp=1", b"first=3,at_sp=3", 1)
        raw = raw.replace(b"pi_prev=4294938246", b"pi_prev=4294888276", 1)
        stamp = runner.logs.verify(TARGET, raw)["cases"][1]["stamp"]
        self.assertEqual(stamp["pi_prev"], stamp["issued"])

    def test_invalid_timing_or_result(self):
        raw = receipt()
        for key in ("build", "arms", "next", "requests", "window", "restored", "fast_on",
                    "arm", "active", "warmup", "imem", "setup", "pi", "submit", "wait", "total", "tail",
                    "wall", "wr_len", "first", "at_sp", "idle", "before", "after", "words", "out_bad",
                    "carrier_bad", "pi_bad", "guard_bad", "act_bad", "dmem_bad", "imem_bad", "errors"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                marker = (","+key+"=").encode()
                left, right = raw.split(marker, 1)
                value = right.split(b",", 1)[0].split(b"\n", 1)[0]
                runner.logs.verify(TARGET, left+marker+b"7"+right[len(value):])
        for src, dst in ((b"at_sp=1", b"at_sp=0"), (b"wr_len=57791", b"wr_len=0"),
                         (b"pi=51000", b"pi=51001"), (b"tail=50", b"tail=49"),
                         (b"END,mode=image_c", b"END,mode=fallback"), (b"HAP,CASE,", b"HAC,CASE,")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))

    def test_extra_records_and_terminal(self):
        for raw in (receipt()+receipt(), receipt()[:-1], b"HAP,FAIL,reason=guard\n"+receipt()):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HAP,FAIL,reason=pi\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.75
