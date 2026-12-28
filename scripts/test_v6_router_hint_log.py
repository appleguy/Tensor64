"""Cold W8/A12 V6J hint receipts, all data synthetic."""
import unittest

from scripts.test_q8_capture import runner
from scripts.test_v6_paired_runs import packet


TARGET = "v6-router-hint"


def receipt():
    lines, emit = packet("V6J")
    emit("BOOT", build="v6hint28", memory=8388608, schema=1, cases=12)
    emit("PLAN", rows=24, cols=768, k=8, wbytes=18432, scale_bytes=96, act_bytes=1536,
         strips=3, tiles=3, code_bytes=352)
    emit("CAL", min=2, max=4)
    for i in range(12):
        fixture = ("regular","edge","zero")[i//4]
        rank = "0/15/8/3/1/23/21/17" if i < 4 else "0/1/2/3/4/5/6/7"
        emit("CASE", id=i, fixture=fixture, cold=1, act=4000, setup=190, work=16700,
             drain=850, rank_count=926, wall=22666)
        t = 100000*i-5100  # the first command crosses Count wrap
        emit("STAMP", id=i, start=t % 2**32, act_end=(t+4000) % 2**32,
             setup_end=(t+4190) % 2**32, work_end=t+20890, drain_end=t+21740, end=t+22666)
        emit("CHECK", id=i, rank=rank, act_bad=0, partial_bad=0, dot_bad=0,
             score_bad=0, rank_bad=0, guard_bad=0, ok=1)
    emit("END", cases=12, errors=0)
    return ("\n".join(lines)+"\n").encode()


class RouterHint(unittest.TestCase):
    def test_pinned_cold_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            262144, "93a53ed8b4337e799b8d0c9c989e997538c6d0374f733e80e09a5ee3e1636585"))
        raw = receipt()
        result = runner.logs.verify(TARGET, raw)
        self.assertFalse(result["timing_usable"])
        cases = result["cases"]
        self.assertEqual(len(cases), 12)
        self.assertEqual(cases[0]["stamp"]["work_end"], 15790)
        self.assertEqual(cases[0]["check"]["rank"], "0/15/8/3/1/23/21/17")
        self.assertEqual(cases[-1]["check"]["rank"], "0/1/2/3/4/5/6/7")
        self.assertTrue(all(c["cold"] and c["wall"] == 22666 for c in cases))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(raw.replace(b"\n", b"\r\n\0").rstrip(b"\0"))
        self.assertEqual(wire.result(TARGET, 0), result)
        for target in ("v6-early-router", "v6-router-layout"):
            with self.assertRaises(ValueError):
                runner.logs.verify(target, raw)

    def test_reject_changed_plan_or_oracle(self):
        raw = receipt()
        for old,new in (("v6hint28", "v6layout28"), ("memory=8388608", "memory=4194304"),
                        ("cases=12", "cases=11"), ("k=8", "k=4"), ("wbytes=18432", "wbytes=18431"),
                        ("scale_bytes=96", "scale_bytes=48"), ("act_bytes=1536", "act_bytes=768"),
                        ("strips=3", "strips=4"), ("tiles=3", "tiles=2"), ("code_bytes=352", "code_bytes=0"),
                        ("min=2", "min=5"), ("CASE,id=4", "CASE,id=5"), ("fixture=edge", "fixture=zero"),
                        ("cold=1", "cold=0"), ("CHECK,id=11", "CHECK,id=1"),
                        ("0/15/8", "15/0/8"), ("0/1/2", "1/0/2"), ("ok=1", "ok=0")):
            with self.subTest(old=old):
                self.assertIn(old.encode(),raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET,raw.replace(old.encode(),new.encode(),1))
        for k in ("act", "partial", "dot", "score", "rank", "guard"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                runner.logs.verify(TARGET,raw.replace((k+"_bad=0").encode(), (k+"_bad=1").encode(), 1))

    def test_reject_even_one_count_at_each_boundary(self):
        raw = receipt()
        for field in ("act", "setup", "work", "drain", "rank_count", "wall", "start", "act_end",
                      "setup_end", "work_end", "drain_end", "end"):
            key = (","+field+"=").encode()
            head,sep,rest = raw.partition(key)
            n = rest.split(b",")[0].split(b"\n")[0]
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, head+sep+str(int(n)+1).encode()+rest[len(n):])

    def test_early_failure_paths(self):
        for line in (b"V6J,FAIL,reason=oracle\n", b"V6J,END,cases=12,errors=1\n"):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(line)
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(TARGET, 0)
        for raw in (receipt()+receipt(), receipt().replace(b"V6J,STAMP,", b"V6L,STAMP,",1), receipt()[:-1]):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.73
