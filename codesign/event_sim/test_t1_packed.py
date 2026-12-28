import unittest

from codesign.event_sim.t1_packed import PAGE, Pool, grant_prefixes, placement, rdram_budget, serve
from codesign.event_sim.t1_traffic import layout, model_geometry


class PackedTest(unittest.TestCase):
    def test_compact_arenas_include_head_embedding_alias(self):
        for kind, bands in (("q4",39),("q4-head",56)):
            model = layout(kind)
            ref = model_geometry(model,48,3)
            with self.subTest(kind=kind):
                size = ref["expert_media_B_by_layer"][0]
                self.assertEqual(size,663552)
                self.assertEqual(ref["retained_head_bands"],bands)
                allocation = placement(48,ref["fixed_media_B"]-ref["retained_head_B"],[size]*12)
                self.assertEqual(list(allocation["pools"]),[size])
                self.assertGreaterEqual(allocation["slack_B"],0)
                rdram = rdram_budget(model,ref)
                regions = sorted(rdram["regions"].values())
                self.assertTrue(all(a[1]<=b[0] for a,b in zip(regions,regions[1:])))
                self.assertEqual(regions[-1][1],8*1024*1024)
                self.assertEqual(rdram["regions"]["pi_landings"][0]%PAGE,0)

    def test_head_cannot_grant_pending_prefix(self):
        posted = [((0,1),PAGE),((0,3),2*PAGE)]
        self.assertEqual(grant_prefixes(posted,1),({(0,1):PAGE},posted[1:]))
        with self.assertRaises(ValueError):
            grant_prefixes(posted,3)

    def test_arena_nonoverlap(self):
        model = layout("mixed")
        ref = model_geometry(model,48,3)
        sizes = ref["expert_media_B_by_layer"]
        m = placement(48,ref["fixed_media_B"]-ref["retained_head_B"],sizes)
        ranges = [(x,x+PAGE) for x in m["forecast"]]
        ranges += [(p,p+PAGE) for p,_ in m["bypass"]]
        ranges += [(t,t+max(sizes)-PAGE) for _,t in m["bypass"]]
        for size,pairs in m["pools"].items():
            ranges += [(p,p+PAGE) for p,_ in pairs]
            ranges += [(t,t+size-PAGE) for _,t in pairs]
        ordered = sorted(ranges)
        self.assertTrue(all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:])))
        self.assertLessEqual(ordered[-1][1],48*1024*1024)

    def test_lease_exchange_and_bypass(self):
        blocks = layout("mixed").expert(0)
        size = sum(b.payload for b in blocks)
        initial = (PAGE,10*PAGE)
        pool = Pool([initial])
        free = [2*PAGE,3*PAGE]
        load = serve(pool,{(0,1):2},{(0,1):4*PAGE},free,[],blocks,size)
        self.assertEqual(pool.live[(0,1)],(4*PAGE,initial[1]))
        self.assertIn(initial[0],free)
        self.assertEqual(load["demand_B"],size-PAGE)
        page = free.pop()
        load = serve(pool,{(0,2):1},{(0,2):page},free,[(5*PAGE,30*PAGE)],blocks,size)
        self.assertEqual(load["bypass"],1)
        self.assertEqual(load["useful_B"],PAGE)
        self.assertIn(page,free)
