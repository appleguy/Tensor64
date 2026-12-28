"""Exercise the common placement scorer with synthetic wrapped Count samples."""
import unittest

from scripts.test_sc64_placement_log import runner, synthetic
from codesign.event_sim import sc64_pi_placement as placement


def fixture():
    return runner.logs.verify("pi-placement", synthetic())


class PlacementScore(unittest.TestCase):
    def test_alias_is_predicted_from_load_addresses(self):
        self.assertEqual(placement.poll_aliases(0x8002c830,0x8002c574),[170])
        self.assertEqual(placement.poll_aliases(0x8002c830+44*82,0x8002c574),[88])
        self.assertEqual(placement.poll_aliases(0x8002c830,0x8002c838,n=1),[])

    def test_scan(self):
        v = dict(v_start=0x00920192,v_sync=525)
        for x,y,expected in [(0,8,"blank"),(140,146,"edge"),(146,166,"active"),
                              (380,402,"edge"),(402,450,"blank"),(524,18,"blank")]:
            self.assertEqual(placement.scan(x,y,v),expected)
        self.assertEqual(placement.scan(146,166,v,2),"edge")
        with self.assertRaises(ValueError):
            placement.scan(0,360,v)

    def test_symmetric_swaps(self):
        s = placement.score(fixture(),0x8002c830,0x8002c574)
        self.assertEqual(len(s["matched"]),8*(42+11))
        self.assertEqual(s["aliases"],[170])
        self.assertEqual(s["by_size"]["64"]["matched"]["partial"]["n"],8)
        self.assertEqual(s["by_size"]["16"]["alias"]["service"]["n"],8)
        self.assertEqual(len(s["bursts"]),2560)
        for m in s["matched"]:
            self.assertLessEqual(m["delta"][0],0)
            self.assertGreaterEqual(m["delta"][1],0)
        for t in s["trains"]:
            self.assertEqual(t["shared_bytes"],0xa8000)

    def test_consistent_frame_change_and_service_delta(self):
        data = fixture()
        for c in data["cases"]:
            c["view"]["origin"] = 0x480000
            for p in c["pi"]:
                if p["dram"] >= 4*placement.MIB:
                    p["service"] = [d+360 for d in p["service"]]
        s = placement.score(data,0x8002c830,0x8002c574)
        self.assertEqual(s["vi_bank"],4)
        self.assertEqual(len(s["matched"]),8*(22+6))
        for t in s["trains"]:
            self.assertEqual(t["shared_bytes"],0x58000)
        m = s["by_size"]["16"]["matched"]["active"]
        self.assertEqual(m["n"],m["positive_min"])
        self.assertTrue(7.5 < m["mean_us"] < 7.9)
        self.assertTrue(all(x["near_mid"]>x["far_mid"] for x in s["matched"]
                            if x["kind"]!="partial"))

    def test_mispaired(self):
        data = fixture()
        data["cases"][1]["pi"][44]["cart"] += 16384
        with self.assertRaises(ValueError):
            placement.score(data,0,0)
