"""Check a complete timed single/dual-bank panel without device access."""
import unittest

from scripts.test_q8_capture import runner
import v6_consumer_stream_log as v


def sample():
    lines = [v.BOOT, v.PLAN]

    def add(tag, **values):
        lines.append("V6S,"+tag+","+",".join(f"{k}={x}" for k,x in values.items()))

    for name, geometry in v.DMEM.items():
        add("DMEM", kind=name, **dict(zip(v.DMEM_FIELDS,geometry)))
    i = 0
    for name, arms in v.ARMS.items():
        prep, case, check = v.dimensions(name)
        del prep["matrices"]
        add("PREP", **prep, repack=500, act=100, setup=333)
        for j, arm in enumerate(arms):
            start = 30000*i - 500
            add("CASE", id=i, arm=arm, warm=int(j == 0), **case, acts=prep["cols"]//256,
                launches=case["tiles"], prime=777, body=23100, tail=201, wall=24078)
            add("STAMP", id=i, start=start % 2**32, prime_end=start+777,
                tail_start=start+23877, end=start+24078)
            add("CHECK", id=i, **check, dmem=0, input=0)
            i += 1
    return ("\n".join([*lines,v.END])+"\n").encode()


class Stream(unittest.TestCase):
    fixture = "v6-consumer-stream"

    def test_panel(self):
        result = runner.logs.verify(self.fixture, sample())
        self.assertFalse(result["timing_usable"])
        self.assertEqual(len(result["cases"]), 20)
        self.assertEqual([c["id"] for c in result["cases"] if c["warm"]], [0,8,16])
        self.assertEqual(result["cases"][0]["stamp"]["end"], 23578)
        self.assertEqual(result["dmem"]["d4"]["w1"], 0xad0)
        self.assertEqual(result["cases"][16]["in"], 27200)

    def test_reject(self):
        good = sample()
        for a,b in ((b"v6strm27",b"bad"),(b"q4=sddsdssd",b"q4=dsdsdsds"),
                    (b"kind=d4",b"kind=s4"),(b"w1=2768",b"w1=0"),
                    (b"setup=333",b"setup=0"),(b"arm=d",b"arm=s"),
                    (b"warm=1",b"warm=0"),(b"tiles=24",b"tiles=48"),
                    (b"acts=3",b"acts=1"),(b"in=29232",b"in=29120"),
                    (b"out=1536",b"out=1532"),(b"launches=16",b"launches=8"),
                    (b"prime=777",b"prime=778"),(b"body=23100",b"body=23101"),
                    (b"tail=201",b"tail=200"),(b"wall=24078",b"wall=24077"),
                    (b"STAMP,id=0",b"STAMP,id=1"),(b"start=4294966796",b"start=4294967296"),
                    (b"prime_end=277",b"prime_end=278"),(b"tail_start=23377",b"tail_start=23378"),
                    (b"end=23578",b"end=23579"),(b"raw=384",b"raw=383"),
                    (b"logits=64",b"logits=63"),(b"guards=0",b"guards=1"),
                    (b"dmem=0",b"dmem=1"),(b"input=0",b"input=1"),(b"ok=1",b"ok=0"),
                    (b"END,cases=20",b"END,cases=19")):
            with self.subTest(field=a):
                self.assertIn(a,good)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(a,b,1))
        for corrupt in (good[:-1], good+good, good.split(b"V6S,CHECK",1)[0]+v.END.encode()+b"\n"):
            with self.assertRaises(ValueError):
                runner.logs.verify(self.fixture,corrupt)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.17
