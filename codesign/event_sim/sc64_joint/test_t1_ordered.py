"""Small constructed waves covering compact placement, overlap and leases."""
import unittest

from ..t1_packed import Lease, Pool, grant_prefixes, placement, serve, transfers
from .t1_ordered import (Arena, PAGE, PI, SD, SECTOR, fragments, layout, model_geometry,
                         pad, schedule)


class OrderedTest(unittest.TestCase):
    def setUp(self):
        self.blocks = layout("q4-head").expert(0)
        self.size = sum(b.payload for b in self.blocks)

    def test_compact_seams(self):
        self.assertEqual(self.size, 1296*SECTOR)
        for phase in range(0,PAGE,8192):
            pieces = fragments(self.blocks,phase)
            self.assertEqual(len(pieces),transfers(self.blocks,0,4*PAGE+phase))
            self.assertEqual(sum(e-s for _,_,s,e in pieces), self.size)
            self.assertEqual([e-s for b,t,s,e in pieces if b=="gate" and t==4],
                             [20480,7168])
            for _,_,s,e in pieces:
                addr = s if s < PAGE else s-PAGE+phase
                self.assertLessEqual(addr%PAGE+e-s, PAGE)

    def test_returns_and_short_last_command(self):
        for ready, jobs in ((self.size,0),(PAGE,5),(0,6)):
            trace = {}
            result = schedule([Lease((0,1),0,10*PAGE+8192,ready)],self.blocks,trace)
            self.assertEqual(result["covered_jobs"], jobs)
            self.assertEqual([r["sectors"] for r in trace["sd"]], [256]*(jobs-1)+[16] if jobs else [])
            self.assertEqual(trace["pi"][0]["required_head"], int(not ready))
            self.assertEqual(trace["pi"][-1]["required_head"], jobs)
            previous = 0
            for piece in trace["pi"]:
                k = piece["required_head"]
                commit = trace["sd"][k-1]["commit_s"] if k else 0
                self.assertAlmostEqual(piece["begin_s"], max(commit, previous))
                previous = piece["begin_s"]+piece["B"]/PI
            self.assertAlmostEqual(previous, max(self.size/PI,(self.size-ready)/SD)+result["extra_s"])
            if ready < self.size:
                self.assertGreater(result["straddles"],0)
                spanning = next(p for p in trace["pi"] if p["logical"] < 2*PAGE < p["logical"]+p["B"])
                self.assertEqual(spanning["required_head"],3-ready//PAGE)
            else:
                self.assertEqual(result["pi_idle_s"],0)

    def test_rank_order_changes_net_wait_not_media(self):
        hit = Lease((0,0),0,4*PAGE,self.size)
        cold = Lease((0,1),PAGE,11*PAGE,0)
        first = schedule([hit,cold],self.blocks)
        last = schedule([cold,hit],self.blocks)
        self.assertEqual(first["covered_B"],last["covered_B"])
        self.assertAlmostEqual(last["extra_s"]-first["extra_s"],self.size/PI)
        self.assertAlmostEqual(last["pi_idle_s"]-last["implied_idle_s"],last["extra_s"])

    def test_returned_ordinal_only(self):
        group = [((0,0),0),((0,1),PAGE)]
        for count in (0,1,2):
            awarded,pending = grant_prefixes(group,count)
            self.assertEqual(len(pending),2-count)
            leases = []
            serve(Pool([(2*PAGE,10*PAGE),(3*PAGE,20*PAGE)]),
                  {(0,0):1,(0,2):1},awarded,[30*PAGE+i*PAGE for i in range(3-count)],
                  [],self.blocks,self.size,leases=leases)
            self.assertEqual([l.ready_B for l in leases],[PAGE if count else 0,0])
            self.assertNotIn(PAGE,[l.prefix for l in leases])
        with self.assertRaises(ValueError):
            grant_prefixes(group,-1)

    def test_lease_checks_hold_bypass_to_join(self):
        for mib,n in ((48,47),(56,60)):
            ref = model_geometry(layout("q4-head"),mib,3)
            geo = placement(mib,pad(ref["fixed_media_B"]-ref["retained_head_B"],SECTOR),
                            ref["expert_media_B_by_layer"])
            arena = Arena(geo)
            pool = Pool(geo["pools"][self.size])
            self.assertEqual(len(pool.empty),n)
            pool.live = {(i,0):pair for i,pair in enumerate(pool.empty)}
            pool.empty.clear()
            pool.visits.update({k:5 for k in pool.live})
            leases = []
            free = list(geo["forecast"])
            grant = free.pop()
            serve(pool,{(0,0):1,(0,1):1},{(0,1):grant},free,geo["bypass"],
                  self.blocks,self.size,leases=leases)
            self.assertEqual(leases[1].prefix, grant)
            self.assertEqual(arena.joined(leases,self.size,{self.size:pool},free),1)
            with self.assertRaisesRegex(ValueError,"same lease"):
                arena.joined([leases[1]]*2,self.size,{self.size:pool},free)
            with self.assertRaisesRegex(ValueError,"aliased"):
                arena.joined(leases,self.size,{self.size:pool},[free[0]]*3)
