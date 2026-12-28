"""Offline resident RSP capture checks with small synthetic counts."""
import unittest

from scripts.test_q8_capture import runner
import v6_consumer_log as consumer


def sample():
    rows = [consumer.BOOT, consumer.PLAN]
    def add(tag, **items):
        rows.append("V6C,"+tag+","+",".join(f"{k}={v}" for k,v in items.items()))
    index = 0
    for name in consumer.SHAPES:
        prep, case, check = consumer.dimensions(name)
        add("PREP",**prep,repack=40,act=30,setup=4)
        for arm in "lssl":
            add("CASE",id=index,**case,arm=arm,wall=2000,act=16,drain=3)
            if arm=="s":
                for tile in range(case["tiles"]):
                    add("TILE",id=index,tile=tile,**{"in":10},launch=4,reduce=8,
                        wait=7,out=3,lo=0 if not tile else 13,hi=16)
            add("CHECK",id=index,**check)
            index += 1
    return ("\n".join(rows+[consumer.END])+"\n").encode()


class Consumer(unittest.TestCase):
    def test_sp_traffic(self):
        r = runner.logs.verify("v6-consumer",sample())
        self.assertEqual([c["in"] for c in r["cases"][::4]],[56880,19488,27200,80736])
        self.assertEqual(sum(len(c["stamps"]) for c in r["cases"]),256)
        self.assertFalse(r["timing_usable"])
        self.assertIn("v6-consumer",runner.IMAGES)

    def test_mutations(self):
        raw = sample()
        for before,after in [(b"v6cons27",b"v6"),(b"pi=0",b"pi=1"),
                             (b"shape=gup4",b"shape=dn4"),(b"arm=l",b"arm=s"),
                             (b"hi=16",b"hi=4"),(b"lo=13",b"lo=17"),
                             (b"tile=0",b"tile=2"),(b"out=3072",b"out=3212"),
                             (b"repack=40",b"repack=0"),(b"in=10",b"in=1000"),
                             (b"act=16",b"act=2000"),(b"raw=768",b"raw=384"),
                             (b"guards=0",b"guards=1"),(b"errors=0",b"errors=1")]:
            self.assertIn(before,raw)
            with self.subTest(before=before),self.assertRaises(ValueError):
                runner.logs.verify("v6-consumer",raw.replace(before,after,1))
        for bad in (raw[:-50],raw+raw,b"T64BENCH,CRASH\n"+raw):
            with self.assertRaises(ValueError):
                runner.logs.verify("v6-consumer",bad)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
