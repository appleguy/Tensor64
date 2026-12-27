"""CPU-only regressions from the capture fixtures. No device or model required."""
import json
import unittest

from scripts import test_q8_capture as fixtures

from . import v6_range_score as ranges
from . import v6_scatter_score as scatter
from . import v6_table_score as table


def decode(probe, raw):
    return json.loads(json.dumps(fixtures.runner.logs.verify(probe, raw)))


class MeasuredBuffers(unittest.TestCase):
    def test_rank_table_mirror(self):
        data = decode("sd-table", fixtures.duo_fixture(table=True))
        schedule = dict(layouts=[dict(code=code,old=8,new=14,uses=10,
                        contribution_ms={"range_resident1":1,"range_resident6":1})
                        for code in (437,460,312)],changed_layers=100,
                        summary={k:{"retune_gain":{"gain_ms":4}}
                                 for k in ("range_resident1","range_resident6")})
        prior = {"cases":[dict(case=c["case"],code=c["handoff"]["choice"]["code"],
                               ranks=c["handoff"]["choice"]["ranks"],depths=c["landed_pages"],
                               posts=c["publications"],launch_ids=c["launch_ids"],carries=c["look_count"],
                               combined=c["combined_count"],wall=c["total_count"]) for c in data["cases"]]}
        result = table.score(data,schedule,prior)
        self.assertEqual(result["metrics"]["pairs"],6)
        self.assertEqual(result["metrics"]["pair_mae"],0)
        self.assertEqual(result["metrics"]["carry_misses"],0)
        self.assertEqual(result["transfer"]["calls"],30)
        self.assertEqual(result["metrics"]["reversed"],60)
        self.assertEqual(result["transfer"]["profiles"]["range_resident1"]["others_unchanged_ms"],1)
        for pair in result["pairs"]:
            self.assertEqual(pair["old"][0],"a")
            self.assertEqual(pair["new"][0],"b")
            self.assertEqual(sum(pair["exposed_by_rank"]),pair["delta"]["exposed"])
        case = data["cases"][0]
        route = next(r for r in case["handoff"]["routes"] if r["slot"]==8)
        route["cart"] = 0x03760000
        with self.assertRaisesRegex(ValueError,"permanent"):
            table.score(data)
        route["cart"] = 0x02e60000
        case["consumer_spans"][0]["winner"] += 1
        with self.assertRaisesRegex(ValueError,"consumer results"):
            table.score(data)

    def test_range_uses_contiguous_joins(self):
        data = decode("sd-range", fixtures.duo_fixture(range_release=True))
        prior = {"cases": [dict(case=case["case"], depths=case["landed_pages"], wall=0,
                                combined=0, carries=0, posts=case["publications"],
                                **{k:case["handoff"]["choice"][k] for k in ("ranks","code","mask")})
                           for case in data["cases"]]}
        result = ranges.score(data, prior)
        self.assertEqual(result["metrics"]["pairs"], 6)
        self.assertEqual(result["metrics"]["missed_prefix_bands"], 0)
        hot = data["cases"][1]
        releases = ranges.posts(hot)
        self.assertEqual([r["gate"] for r in releases], [10,14,17,21,27,31])
        hot["publications"][1]["ack_sectors"] += 1
        with self.assertRaisesRegex(ValueError, "acknowledgement"):
            ranges.posts(hot)
        hot["publications"][1]["ack_sectors"] -= 1
        hot["publications"][1]["head"] -= 1
        with self.assertRaisesRegex(ValueError, "HEAD"):
            ranges.posts(hot)

    def test_clock_domains_do_not_merge(self):
        data = decode("pi-scatter", fixtures.projection_fixture(True))
        prior = dict(cases=[dict(case=name, order=0) for name in scatter.ORDER],
                     metrics=dict(raw_saved=0), pairs_u_minus_s=scatter.PAIRS)
        data["trace_usable"] = False
        arm = data["projection"][1]
        arm["trace"]["problems"] = ["s1: disjoint marker brackets by 400 ns"]
        metrics = scatter.score(data, prior)["metrics"]
        self.assertEqual(metrics["complete_local_jobs"], 252)
        self.assertEqual(metrics["aligned"], 3)
        self.assertEqual(metrics["first_complete"], 0)
        self.assertEqual(metrics["interval_saved_ms"], 0)
        arm["trace"]["lost"] = 1
        with self.assertRaisesRegex(ValueError, "clock-alignment"):
            scatter.score(data, prior)
        arm["trace"]["lost"] = 0
        arm["cross"]["descriptors"][0]["cart"] += 512
        with self.assertRaisesRegex(ValueError, "slot identity"):
            scatter.score(data, prior)

    def test_clock_and_wrap(self):
        self.assertEqual(scatter.dt(2**32-3, 4), 7)
        lo, hi = scatter.stamp_bound([2**32-15000, 2**32-14999], [0,1], 320000, 320)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        with self.assertRaises(ValueError):
            scatter.dt(12, 11)


if __name__ == "__main__":
    unittest.main()
