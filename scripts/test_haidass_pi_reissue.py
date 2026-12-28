"""Synthetic HPI frames, including PI reissue branches absent at fallback clocks."""
import unittest

from scripts.test_v6_paired_runs import packet
import haidass_pi_reissue_log as hpi


TARGET = "haidass-pi-reissue"


def receipt(physical=True, outcome="hit"):
    lines, emit = packet("HPI")
    mode = "image_c" if physical else "fallback"
    boot, tuned = 0x03071240, 0x000f0028
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", **hpi.BOOT)
    emit("PLAN", **hpi.PLAN)
    for cut in hpi.CUTS:
        emit("CUT", **dict(zip(hpi.KEYS["CUT"].split(), cut)))
    for i, arm in enumerate("cscssccssccssc"*2):
        def tick(at):
            # id=3 observes its first clear poll at Count zero.
            return ((i-3)*100000-17815+at) % 2**32

        held = i < 14
        sparse = arm == "s"
        moved = sparse and outcome in ("hit", "edge")
        polled = sparse and outcome not in ("busy", "busy_done", "skip")
        n = 0 if not sparse or outcome == "skip" else 5 if outcome == "busy" else 1 if held else 4
        samples = []
        prev = 50
        for j in range(n):
            final = j == n-1
            target = 17675+2048*j
            stamp = 100+target
            if final and outcome in ("edge", "late"):
                stamp = 100+26705
            end = stamp+(64 if outcome == "edge" else 65 if outcome == "late" else 40)
            status = 8 if polled and final else 1
            if status == 1:
                prev = stamp
            samples.append(dict(id=i, n=j, target=target, stamp=tick(stamp), end=tick(end),
                                pi=status, done=int(final and outcome in ("done", "busy_done"))))
        work_end = 45100 if sparse else 45000
        idle0 = end if polled else work_end+20
        issue = idle0+10 if moved else max(idle0, work_end)+10
        idle1 = issue+50+(38000 if held else 31000)
        wall = idle1+20
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot,
             restored=boot, fast_on=on, fast_end=on, fast_off=off, window=90000, ok=1)
        emit("CASE", id=i, pool="held" if held else "split", arm=arm, warmup=int(i%14 < 2),
             moved=int(moved), polls=n, wall0=tick(0), wall1=tick(wall), wall=wall,
             work=work_end-100, tail=wall-work_end)
        emit("SP", id=i, call=tick(100), wb=tick(200), queued=tick(300),
             flush=tick(27500 if outcome == "skip" else 400), done=tick(work_end-2000), output=tick(work_end))
        emit("PI", id=i, piece=0, begin=tick(0), len0=tick(30), len1=tick(50), prev=tick(prev),
             idle=tick(idle0), first=1, last=8)
        emit("PI", id=i, piece=1, begin=tick(issue), len0=tick(issue+30), len1=tick(issue+50),
             prev=tick(idle1-10), idle=tick(idle1), first=1, last=8)
        for s in samples:
            emit("POLL", **s)
        emit("CHECK", id=i, words=224, raw_bad=0, out_bad=0, pi_bad=0, carrier_bad=0, act_bad=0,
             guard_bad=0, ok=1)
    emit("END", mode=mode, cases=28, errors=0, restored=1)
    return lines


class HPI(unittest.TestCase):
    def test_matched_controls_and_rollover(self):
        for physical in (True, False):
            result = hpi.verify(receipt(physical))
            self.assertEqual(result["timing_usable"], physical)
            self.assertEqual(result["warmup_ids"], [0, 1, 14, 15])
            self.assertEqual(result["cases"][3]["pi"][0]["idle"], 0)
            self.assertEqual(result["cases"][17]["poll_ticks"], 160)
            for row in result["cases"]:
                self.assertEqual(row["wall"], row["launch"] + row["work"] + row["tail"])
                self.assertEqual(row["work"], sum(row[k] for k in ("writeback", "enqueue", "flush", "fence", "unpack")))
                self.assertEqual(row["tail"], row["deferred_launch"] + row["drain"] + row["clear"])

    def test_hit_or_defer(self):
        for outcome in ("hit", "busy", "busy_done", "edge", "late", "done", "skip"):
            with self.subTest(outcome=outcome):
                r = hpi.verify(receipt(outcome=outcome))
                self.assertEqual(sum(x["moved"] for x in r["cases"]), 14 if outcome in ("hit", "edge") else 0)
                self.assertEqual(r["cases"][1]["pi0_polled"], outcome in ("hit", "edge", "late", "done"))

    def test_bad_layout_clocks_and_evidence(self):
        for prefix, original, wrong in (
                ("CUT,pool=split,piece=0", "cart=6265920", "cart=6265921"),
                ("PROFILE,id=2,", "ok=1", "ok=0"),
                ("CASE,id=2,", "warmup=0", "warmup=1"),
                ("CASE,id=3,", "moved=1", "moved=0"),
                ("CASE,id=3,", "work=45000", "work=44999"),
                ("POLL,id=3,", "pi=8", "pi=12"),
                ("POLL,id=3,", "done=0", "done=1"),
                ("POLL,id=3,", "target=17675", "target=17676"),
                ("POLL,id=17,n=1,", "pi=1", "pi=8"),
                ("PI,id=3,piece=0", "idle=0", "idle=1"),
                ("PI,id=3,piece=1", "begin=10", "begin=0"),
                ("PI,id=3,piece=1", "prev=38050", "prev=70"),
                ("PI,id=3,piece=1", "last=8", "last=9"),
                ("CHECK,id=1,", "out_bad=0", "out_bad=1"),
                ("END,", "restored=1", "restored=0")):
            with self.subTest(prefix=prefix, wrong=wrong):
                lines = receipt()
                index = next(i for i, line in enumerate(lines) if line.startswith("HPI,"+prefix))
                self.assertIn(original, lines[index])
                lines[index] = lines[index].replace(original, wrong)
                with self.assertRaises(ValueError):
                    hpi.verify(lines)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.207
