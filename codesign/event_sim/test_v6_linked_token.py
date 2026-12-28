import unittest

from .v6_linked_token import compact_early, head_replay, media_sectors, memory


class LinkedTokenTest(unittest.TestCase):
    def test_packed_expert_conserves_sector_geometry(self):
        layer = dict(gate=432, up=432, down=420)
        self.assertEqual(media_sectors(0,2448,layer),1494)
        old = dict(gate=816,up=816,down=544)
        stamps = list(range(270000,2160001,270000))
        self.assertEqual(compact_early(stamps,[0]*8,old),stamps)
        out = compact_early(stamps,[0,1,2,3]*2,layer)
        self.assertEqual(out,sorted(set(out)))
        self.assertLess(out[-1],stamps[-1])

    def test_shared_pool_and_reclaimed_prompt_rows(self):
        self.assertTrue(memory(39,0,True)["nominal_fits"])
        self.assertFalse(memory(39,0,True)["aligned_fits"])
        self.assertTrue(memory(38,1,True)["aligned_fits"])
        self.assertTrue(memory(36,1,False)["nominal_fits"])
        self.assertFalse(memory(36,2,False)["nominal_fits"])

    def test_cached_head_removes_only_join_dependency(self):
        parts = [dict(launch_lo=0,join_lo=1,join_hi=8,bytes=512,part=0,offset=0)]
        band = dict(band=0,slot=0,compute_lo=10,compute_hi=20,compute=10,parts=parts)
        zero = {"total":0}
        section = {"total":22,"bands":[band],"kernel":zero,"activation":zero,
                   "global":{"total":0,"gap":0}}
        self.assertEqual(head_replay(section,0)["count"],22)
        self.assertEqual(head_replay(section,1,cached_cost=3)["count"],17)
        self.assertEqual(head_replay(section,0,cached_ids=set()),head_replay(section,0))
        self.assertEqual(head_replay(section,0,cached_cost=3,cached_ids={0}),
                         head_replay(section,1,cached_cost=3))
        with self.assertRaises(ValueError):
            head_replay(section,0,cached_ids={1})

    def test_scattered_cache_preserves_join_and_destination(self):
        bands = []
        for i, launch in enumerate((0, 9, 18, 27)):
            part = dict(launch_lo=launch,join_lo=launch+1,join_hi=launch+8,
                        bytes=512,part=0,offset=0)
            bands.append(dict(band=i,slot=i%2,compute_lo=launch+10,
                              compute_hi=launch+20,compute=10,parts=[part]))
        section = {"total":49,"bands":bands,"kernel":{"total":0},
                   "activation":{"total":0},"global":{"total":0,"gap":0}}
        events = head_replay(section,0,cached_cost=3,cached_ids={1})["events"]
        consumers = {e["band"]:e for e in events if e["kind"]=="head_consumer"}
        pieces = [e for e in events if e["kind"]=="head_pi"]
        self.assertEqual([e["band"] for e in pieces],[0,2,3])
        self.assertGreaterEqual(pieces[1]["start"],consumers[0]["end"])
        self.assertGreaterEqual(pieces[1]["start"],consumers[1]["start"])
        for piece in pieces:
            self.assertLessEqual(piece["end"],consumers[piece["band"]]["start"])
