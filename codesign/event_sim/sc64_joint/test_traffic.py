"""Small self-contained controls for the variable traffic chip fixture."""
import unittest

from .chains import read_chain, trials
from .paced import card_costs, schedule
from .replay_score import decode
from .state_trace import activity, trace
from .traffic import Plan, Read, Write, legacy, prefix, rank, seam_control


class TestTraffic(unittest.TestCase):
    def test_state_capture(self):
        words = "TRSTATUS,11,34828\nTRWORD,0,4,0,0\nTRWORD,1,4,1,25089\n"
        words += "TRWORD,2,5,2,3\nTRWORD,3,0,8180,0\nTRWORD,4,5,1,0\nTRWORD,5,4,1,25090\n"
        self.assertEqual(trace("TRSTATUS,0,2048\n",0),[])
        self.assertEqual(activity(trace(words,11)),
                         dict(events=6, markers=3, time_only=1, states=2, dat=1, dma=1, clock_stop=0))
        for old,new in [("34828","34826"),("25090","0"),(",5,2,3",",2,2,3"),(",5,2,3",",5,2,8")]:
            with self.assertRaises(ValueError):
                trace(words.replace(old,new),11)

    def test_prefix(self):
        resident = prefix("stable213", 0, 282).check()
        self.assertEqual(sum(x.size for x in resident.reads), 282*56832)
        self.assertEqual(len(resident.reads), 625)
        short = prefix("stable213", 125, 126, fill=True).check()
        self.assertEqual(short.writes[0].sectors, 111)
        self.assertEqual([(r.cart, r.size) for r in short.reads],
                         [(0x2839000, 28416), (0x283FF00, 256), (0x2840000, 28160)])
        self.assertEqual(len(prefix("aligned62", 0, 131).check().reads), 262)
        self.assertEqual([r.size for r in prefix("stable213", 83, 84).reads],
                         [28416, 27904, 512])

    def test_cold_and_mixed(self):
        for down, n in ((288, 1332), (420, 1518)):
            for slot in (-1, 69, 125):
                p = rank(down, slot).check()
                self.assertEqual(sum(w.sectors for w in p.writes), n-(111 if slot >= 0 else 0))
                self.assertEqual(sum(r.size for r in p.reads), n*512)
                if slot >= 0:
                    self.assertEqual(p.writes[0], Write(0x2d2de00, 107, 7111))
        q = legacy().check()
        self.assertEqual(len(q.reads), 114)
        self.assertEqual(sum(r.size for r in q.reads), 64*104448)
        self.assertEqual(sum(w.sectors for w in q.writes), 3*2448)

    def test_native_releases(self):
        for d, tail in ((288, [187, 148, 148, 74]), (420, [218, 210, 210, 105])):
            base = rank(d, 125).check()
            recut = rank(d, 125, rank_index=3, release="d-complete").check()
            self.assertEqual([w.sectors for w in recut.writes[-4:]], tail)
            self.assertEqual(base.writes[:-4], recut.writes[:-4])
            self.assertEqual([r._replace(need=0) for r in base.reads],
                             [r._replace(need=0) for r in recut.reads])
            self.assertNotEqual(base.reads, recut.reads)
        cases = list(trials())
        self.assertEqual(len({p.name for _, p, _, _ in cases}), 48)
        gap = cases[-1][1].writes
        self.assertEqual(gap[0].lba+112, gap[1].lba)
        with self.assertRaises(ValueError):
            read_chain(base, "", (4, 50))

    def test_invalid_ownership(self):
        for r in (Read(0, 512, 0, 0), Read(0, 1536, 1, 0), Read(0, 512, 1, 512),
                  Read(131064, 16, 0, 0)):
            with self.assertRaises(ValueError):
                Plan("bad", (Write(0, 2, 0),), (r,)).check()
        with self.assertRaises(ValueError):
            Plan("bad", (Write(0, 2, 0), Write(512, 1, 1)), ()).check()

    def test_completion_and_drive(self):
        p = Plan("tiny", (Write(0, 2, 0),), (Read(0, 512, 1, 0),))
        fake = ("RPI,0,0,512,1,1,0,120,130,150,2,0,0,0,0\n"
                "RSD,0,0,2,10,80,85,90,95,100,120\n"
                "REND,256,0,0,-1,0,0,64,0,0,0,1,0,1,150,150,0,0,0,0,0\n"
                "REPLAY_OK\n")
        out = decode(p, fake)
        self.assertEqual(out["sd"][0]["ack_to_commit"], 5)
        for before, after in (("REPLAY_OK", ""), ("90,95", "90,89"),
                              ("120,130", "119,130"), ("150,2", "150,0")):
            with self.assertRaises(ValueError):
                decode(p, fake.replace(before, after))

    def test_wrap_negative(self):
        p = seam_control().check()
        fake = ("RPI,0,42204928,28416,0,0,0,0,81,55550,5,14080,14080,0,0\n"
                "REND,14208,14080,14080,128,0,0,0,0,0,0,71,0,0,55550,55550,0,0,0,0,0\n"
                "REPLAY_OK\n")
        self.assertEqual(decode(p, fake)["end"]["first_bad"], 128)
        with self.assertRaises(ValueError):
            decode(p, fake.replace(",128,", ",129,"))

    def test_card_control(self):
        cases = [dict(trace=dict(problems=[], jobs=[dict(dat_ns=n)])) for n in (44970, 45010)]
        p = Plan("fixture", (Write(0, 2, 0),), ()).check()
        fit = card_costs(cases, p.writes)
        self.assertEqual(fit, [101])
        self.assertEqual(schedule(p, 100, fit), "100\n101\n")
        with self.assertRaises(ValueError):
            schedule(p, 100, [0])
