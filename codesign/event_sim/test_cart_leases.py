"""Physical overwrite regressions independent of the scheduler's ACK tests."""
from itertools import product
import unittest

from .cart_leases import Claim, clearance, cleared, compile_fences
from .test_v6_search_adapter import model
from .v6_cart_leases import place
from .v6_lease_search import landing, layout_menu
from .v6_pi_lookahead import simulate, Policy
from .v6_prefix_depth import SCRATCH
from .v6_schedule import BANDS, BUNDLE, PAGE, SECTOR, TOP


class Clearance(unittest.TestCase):
    def test_partial_end_and_past_writers(self):
        claims = (Claim(5, 6, 0, 100), Claim(11, 8, 1, 20), Claim(6, 4, 2, 0))
        self.assertEqual(clearance(7, 9, claims), ((0,104),(2,3)))
        self.assertEqual(clearance(0, 5, claims), ())
        self.assertEqual(clearance(11, 20, claims), ((1,28),))
        deps = compile_fences([(c,) for c in claims])
        self.assertEqual(deps, ((), (), ((0,105),)))
        self.assertFalse(cleared(deps[-1], [104, 999, 0]))
        self.assertTrue(cleared(deps[-1], [105, 0, 0]))

    def test_many_consumers_and_two_regions(self):
        a = (Claim(10, 5, 0, 2), Claim(10, 5, 1, 0))
        posts = (a, (Claim(12, 3, 2, 0), Claim(20, 2, 2, 3)))
        self.assertEqual(compile_fences(posts, regions=((10,15),(20,22)))[1],
                         ((0,7), (1,5)))
        with self.assertRaises(ValueError):
            compile_fences([(Claim(13, 8, 0, 0),)], regions=((10,15),(20,22)))
        with self.assertRaises(ValueError):
            compile_fences([a], initial=(Claim(14, 2, 3, 0),))
        with self.assertRaises(ValueError):
            compile_fences([(a[0], Claim(11, 5, 0, 5))])

    def test_exhaustive_small_domains(self):
        for start, size, offset in product(range(5), range(1,6), range(3)):
            live = Claim(start, size, 0, offset)
            for lo, n in product(range(7), range(1,5)):
                f = clearance(lo, lo+n, [live])
                for joined in range(offset, offset+size+1):
                    unread = set(range(start+joined-offset, start+size))
                    self.assertEqual(cleared(f,[joined]), unread.isdisjoint(range(lo,lo+n)))


class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = model().services["resident1"]

    def replay(self, plan, policy=Policy()):
        result = simulate(self.s, plan.depths, policy, placement=plan,
                          detail=True, redispatch=True)
        # For every overwritten interval in the actual cart address space,
        # enumerate all previous PI readers and compare their recorded joins.
        by_rank = [[] for _ in range(TOP)]
        offsets = [0]*TOP
        for t in sorted(result["pi"], key=lambda t:(t["band"], t["part"])):
            rank = t["band"]//BANDS
            self.assertEqual(t["cart"], plan.address(rank, offsets[rank]))
            self.assertEqual(t["cart"]//(PAGE*SECTOR), (t["cart"]+t["size"]-1)//(PAGE*SECTOR))
            offsets[rank] += t["size"]//SECTOR
            self.assertGreaterEqual(t["head"], t["need"])
            by_rank[rank].append(t)
        self.assertEqual(offsets,[BUNDLE]*TOP)
        for post, stage in zip(result["posts"],plan.releases,strict=True):
            begin = SCRATCH + stage.claim.address*SECTOR
            end = SCRATCH + stage.claim.end*SECTOR
            self.assertGreaterEqual(post[3],stage.head)
            self.assertEqual(begin, plan.address(stage.rank,stage.claim.offset))
            for rank in range(stage.rank):
                for t in by_rank[rank]:
                    if begin < t["cart"]+t["size"] and t["cart"] < end:
                        self.assertLessEqual(t["joined"],post[-2])
        return result

    def test_original_address_replay(self):
        for depths in ((0,0,0,0),(4,3,0,0),(1,4,2,0),(4,4,4,4)):
            ref = simulate(self.s,depths,Policy(),redispatch=True,detail=True)
            got = self.replay(place(depths,depths,10))
            for field in ("ticks","posts","reads","pi","stats"):
                self.assertEqual(got[field],ref[field])

    def test_alias_two_ranks_back(self):
        for guard in (False,True):
            for d in ((0,0,0,0),(3,2,1,4),(4,4,4,4)):
                plan = place(d,(10,0,10,0),20,guard=guard)
                self.assertEqual(plan.releases[1].fence, ())
                self.assertEqual(plan.releases[3].fence[0][0],0)
                r = self.replay(plan,Policy(longer=True,test=128))
                if not guard:
                    self.assertEqual(r["posts"][1][3],0)
                    self.assertEqual(r["posts"][2][3],0)

    def test_range_guard(self):
        for d in ((0,0,0,0),(4,3,0,0),(2,2,2,2),(1,3,4,1)):
            spec = place(d,d,10,guard="range")
            for i in range(3):
                first = sum(10-n for n in d[:i])
                self.assertEqual(spec.releases[2*i+1].head,first+6-d[i])
                self.assertEqual(spec.releases[2*i+2].head,first+10-d[i])
            for policy in (Policy(),Policy(longer=True,rank_mask=14,test=128)):
                r = self.replay(spec,policy)
                self.assertEqual(r["posts"], self.replay(place(d,d,10,guard=False),policy)["posts"])
        with self.assertRaises(ValueError):
            place((2,0,0,0),(0,0,0,0),10,guard="range")

    def test_edge_ownership(self):
        d = (4,3,0,0)
        owners = (0,4,1,2,5,6,3,-1)
        # The reversed edge is free for A, the next page needs A's
        # fourth join. B cannot use its own hot page in this policy.
        extra,hot = landing(d,owners,0,range(7,-1,-1))
        self.assertEqual(extra,(1,2,8,8))
        for _,cold in layout_menu(d,extra):
            self.replay(place(d,cold,18,guard=False,hot=hot))
        with self.assertRaises(ValueError):
            landing(d,owners,1,range(8))
        with self.assertRaises(ValueError):
            landing(d,owners,0,[0]*8)
        n,slots = landing((1,0,1,0),[-1]*8,5,range(8))
        self.assertEqual(n,(8,8,8,8))
        self.assertEqual(slots,((18,),(),(20,),()))

    def test_live_post_page(self):
        hot = ((10,),(),(),())
        plan = place((1,0,0,0),(0,10,0,0),20,guard=False,hot=hot)
        self.assertEqual(((0,PAGE),), plan.releases[1].fence)
        self.replay(plan)
        with self.assertRaises(ValueError):
            place((0,1,0,0),(1,0,0,0),11,hot=((),(10,),(),()))
        with self.assertRaises(ValueError):
            place((0,0,0,0),(1,0,0,0),10)
        with self.assertRaises(ValueError):
            place((1,1,0,0),(1,0,0,0),10,hot=((10,),(10,),(),()))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.19
