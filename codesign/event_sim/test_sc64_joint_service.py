"""Known synthetic timings, including a wrap before the first SD job."""
import unittest
from statistics import mean

from scripts.test_sc64_joint_log import synthetic, runner
from codesign.event_sim import sc64_joint_service as s


def fixture():
    return runner.logs.verify("joint", synthetic())


class JointService(unittest.TestCase):
    def test_mirrors(self):
        result = s.analyze(fixture())
        self.assertEqual(s.metrics(result)["pi_busy_seen"], 1280)
        self.assertEqual([p["joint"] for p in result["paired"]],
                         ["j64_2","j64_7","j16_4","j16_5"])
        for pair in result["paired"]:
            # This fixture starts PI before the first DAT edge.
            self.assertEqual(pair["sd_ids"], list(range(14)))
            self.assertEqual(pair["pi_ids"][0], 1)
            self.assertLess(pair["pi_dma_min"], pair["common_count"])
            self.assertGreater(pair["pi_dma_min"], 3_800_000)
            for key in ("pi", "sd"):
                self.assertEqual(pair[key]["ratio_mid"], 1)
        for lo, mid, hi in zip(*(result["curves"][k] for k in ("low", "mid", "high"))):
            self.assertLess(lo["joint_count"],lo["solo_count"])
            self.assertEqual(mid["joint_count"],mid["solo_count"])
            self.assertGreater(hi["joint_count"],hi["solo_count"])

    def test_gap_is_not_service(self):
        c = fixture()["cases"][2]
        p = s.score_pi(c)
        self.assertEqual(p["requests"],64)
        self.assertEqual(p["gap_mid"]["n"],63)
        self.assertAlmostEqual(mean(p["train_count"]),
                               mean(p["service"]["count"]) + mean(p["gap_count"]))
        self.assertLess(p["host_MBps"],p["service"]["midpoint_MBps"])
        self.assertEqual(p["below_1MiB"],None)
        self.assertEqual(p["above_1MiB"],p["service"])

    def test_invalid_alignment_keeps_cpu_timing(self):
        r = fixture()
        r["cases"][4]["trace"]["problems"].append("no overlap")
        d = s.analyze(r)
        self.assertEqual(d["curves"],{})
        self.assertFalse(d["trace_usable"])
        self.assertIn("p64_train_MBps", s.metrics(d))
        self.assertNotIn("pi65536_ratio", s.metrics(d))

    def test_delayed_observation(self):
        r = fixture()
        x = s.analyze(r)
        r["cases"][2]["guest_count"] += 7000
        y = s.analyze(r)
        self.assertEqual(x["curves"], y["curves"])
        self.assertGreater(x["cases"]["j64_2"]["sd"]["post_to_observed_MBps"],
                           y["cases"]["j64_2"]["sd"]["post_to_observed_MBps"])

    def test_rejected_mismatch(self):
        for name, value in (("dram", 0), ("bytes", 99), ("cart", 2)):
            r = fixture()
            r["cases"][2]["pi"][1][name] = value
            with self.assertRaisesRegex(ValueError, "PI controls differ"):
                s.analyze(r)

    def test_no_dropped_edge(self):
        r = fixture()
        r["cases"][0]["trace"]["jobs"].pop()
        with self.assertRaises(ValueError):
            s.analyze(r)
