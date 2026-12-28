"""Independent exhaustive toy splits and direct descriptor/PI event checks."""
import itertools
import unittest

from .t1_stream import (HEAD, Lease, MODES, PAGE, PI, SD, SECTOR, SIZE, UNIT,
                        evaluate, minimize, plan, pressure, recipe, starts)


class StreamTest(unittest.TestCase):
    def test_discrete_minimum_vs_full_integer_search(self):
        for first in ((0,0,2,2,4,5,5,7,7), (0,1,2,3,4,5,6,7,8), (0,)*9):
            def lag(sizes):
                at, waits = 0, []
                for n in sizes:
                    waits.append((at+n)*PI-first[at]*SD)
                    at += n
                return max(waits)
            options = [x for x in itertools.product(range(1,5),repeat=3) if sum(x)==len(first)]
            split = minimize(first,3,limit=4)
            self.assertEqual(sum(split),len(first))
            self.assertEqual(lag(split),min(map(lag,options)))
        with self.assertRaises(ValueError):
            minimize(first,2,limit=4)

    def test_all_compact_tail_phases(self):
        for phase in range(0,PAGE,8192):
            self.assertEqual(starts(phase)[-108],1040-108)
            for mode,n in (("stock",5),("cut",5),("phase",5),("extra",6)):
                counts = recipe(phase,mode)
                self.assertEqual((sum(counts),len(counts)),(1040,n))
                self.assertTrue(all(1<=k<=256 for k in counts))
            self.assertLess(pressure(phase,"cut"),pressure(phase,"stock"))
            self.assertLessEqual(pressure(phase,"phase"),pressure(phase,"cut"))
            self.assertLess(pressure(phase,"extra")*UNIT+HEAD,pressure(phase,"phase")*UNIT)

    def test_every_four_rank_state_matches_explicit_plan(self):
        for rank in itertools.product((0,PAGE,SIZE), repeat=4):
            leases = [Lease((1,i),i*PAGE,(4+5*i)*PAGE+i*8192,n) for i,n in enumerate(rank)]
            controls = {}
            for mode in MODES:
                p = plan(leases,mode)
                t,extra,order = evaluate(leases,mode)
                returns, pi = [0],0
                for w in p.writes:
                    returns.append(returns[-1]+w.sectors*SECTOR/SD)
                for r in p.reads:
                    pi = max(pi,returns[r.need])+r.size/PI
                self.assertAlmostEqual(t,pi+extra*HEAD)
                self.assertEqual([r.slot for r in p.reads if r.band==0],list(order))
                self.assertEqual(sum(r.size for r in p.reads),4*SIZE)
                self.assertEqual(sum(w.sectors*SECTOR for w in p.writes),4*SIZE-sum(rank))
                self.assertEqual(len(p.writes),extra+6*rank.count(0)+5*rank.count(PAGE))
                self.assertEqual([i for i in order if rank[i]<SIZE],
                                 [i for i,n in enumerate(rank) if n<SIZE])
                controls[mode] = t
            for a,b in (("cut","ordered"), ("phase","cut"), ("resident","ordered"),
                        ("both","resident"), ("resident_phase","both"), ("one_more","resident_phase")):
                self.assertLessEqual(controls[a],controls[b]+1e-12)
