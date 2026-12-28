"""Offline coverage for signed stream PI lookahead, sparse samples and tail."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-head-signed-stream"
WINNERS = {"b": (827, 0x4297b2f6), "t": (31934, 0x42317f46)}


def receipt(physical=True):
    lines, emit = packet("V6HS")
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    boot, tuned = 0x03071240, 0x000f0028
    impls, arms = "dppdpddpdd", "bbbbbbbbtt"
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6hss28", memory=8388608, schema=1, cases=10)
    emit("PLAN", impl=impls, arms=arms, rows=104, bands=16, bytes=1048320)
    emit("INIT", claim=2145)

    def window(scope, i):
        emit("PROFILE", scope=scope, id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=8500, ok=1)

    def slot(arm, b):
        tail = arm == "t"
        n = 45360 if tail else 65520
        src = 0x102afff0 if tail else 0x101a0000+65520*b+32*(b//2)
        dst = 0x620040 if tail or b%2 else 0x600040
        return dict(b=b, src=hex(src), dst=hex(dst), bytes=n, wr_len=n-1)

    for i, (a, impl) in enumerate(zip(arms, impls)):
        window("case", i)
        count, rows = (16, 1664) if a == "b" else (1, 72)
        start = (40000*i-200) % 2**32

        def tick(at):
            return (start+at) % 2**32

        # Issue b+1 between joining and consuming b. The first case wraps.
        join, issue, bands = 150, 110, []
        for b in range(count):
            work = join+(90 if b+1 < count else 50)
            if b in (0, 1, count-1):
                bands.append(dict(id=i, **slot(a, b), issue_start=tick(issue), len_end=tick(issue+20),
                                  issue_end=tick(issue+30), join_start=tick(join), join_end=tick(join+40),
                                  work_start=tick(work), prime_end=tick(work+10), tail_start=tick(work+100),
                                  sp_end=tick(work+120), work_end=tick(work+125), select_end=tick(work+150),
                                  issue_status=0, join_status=int(b == 0)))
            issue, join = join+50, work+160
        emit("CASE", id=i, arm=a, impl=impl, rows=rows, bands=count, bytes=rows*630, cmds=count,
             setup=5400, imem=230, prep=100, pi_open=count*30, pi_join=count*40, work=count*120,
             prime=count*10, drain=count*20, select=count*25, total=join, start=start, end=tick(join))
        for record in bands:
            emit("BAND", **record)
        arg, bits = WINNERS[a]
        emit("CHECK", id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, len_bad=0,
             argmax=arg, logit_bits=hex(bits), ok=1)

    for i in range(17):
        window("transport", i)
        a, b = ("b", i) if i < 16 else ("t", 0)
        emit("TRANSPORT", id=i, arm=a, **slot(a, b), alias_changed=7, bad=0)
    emit("END", mode=mode, cases=10, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class SignedStream(unittest.TestCase):
    def test_wire_and_mac(self):
        self.assertEqual(runner.IMAGES[TARGET],
                         (2867200, "eadabda3a2b201a4149d16d1feeb772cfe631f50966153f018bbfe059ef1dc93"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_head_stream_log"), modules.index("v6_head_signed_stream_log"))
        self.assertLess(modules.index("v6_head_signed_stream_log"), modules.index("q8_capture_log"))
        for physical in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(len(result["profiles"]), 10)
            self.assertEqual(len(result["transport_profiles"]), 17)
            self.assertEqual(sum(p["bytes"] for p in result["transport"]), 1093680)
            first = result["cases"][0]
            self.assertLess(first["end"], first["start"])
            self.assertEqual([s["b"] for s in first["samples"]], [0, 1, 15])
            self.assertEqual(first["samples"][1]["issue_start"], 0)
            for c in result["cases"]:
                self.assertEqual(c["total"], c["prep"]+c["pi_open"]+c["pi_join"]+c["work"]+c["select"]+c["residual"])
                self.assertEqual(c["work"], c["prime"]+c["body"]+c["drain"])
                self.assertEqual(len(c["samples"]), 3 if c["id"] < 8 else 1)
                for s in c["samples"]:
                    self.assertEqual((s["work"], s["dispatch"], s["body"]), (120, 5, 90))

    def test_corrupt(self):
        raw = receipt()
        for src, dst in ((b"v6hss28", b"v6headpipe28"), (b"impl=dppd", b"impl=dpdp"),
                         (b"claim=2145", b"claim=0"), (b"scope=case", b"scope=transport"),
                         (b"rows=1664", b"rows=104"), (b"cmds=16", b"cmds=17"),
                         (b"imem=230", b"imem=5400"), (b"total=4110", b"total=4109"),
                         (b"src=0x101a0000", b"src=0x100a0000"), (b"dst=0x620040", b"dst=0x600040"),
                         (b"src=0x102afff0", b"src=0x102b0000"), (b"wr_len=65519", b"wr_len=65520"),
                         (b"issue_start=0,", b"issue_start=4294967285,"), (b"join_start=200,", b"join_start=180,"),
                         (b"join_status=1", b"join_status=4"), (b"issue_status=0", b"issue_status=1"),
                         (b"sp_end=160,", b"sp_end=165,"), (b"work=1920", b"work=359"),
                         (b"pi_open=30,", b"pi_open=31,"), (b"prime=10,", b"prime=9,"),
                         (b"drain=20,", b"drain=21,"), (b"select=25,", b"select=24,"),
                         (b"raw_bad=0", b"raw_bad=1"), (b"dmem_bad=0", b"dmem_bad=1"),
                         (b"argmax=", b"argmax=9"), (b"logit_bits=0x", b"logit_bits=0x1"),
                         (b"alias_changed=7", b"alias_changed=0"), (b"alias_changed=7", b"alias_changed=313"),
                         (b"id=16,arm=t", b"id=16,arm=b"), (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))
        for value in (raw + raw, raw[:-1], raw.replace(b"V6HS,BAND", b"V6H,BAND", 1)):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, value)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6HS,FAIL,reason=profile_overlap\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.101
