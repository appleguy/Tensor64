"""The first-token bound on a five-job prompt worked out by hand."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "whole_token"))
import joint


def prompt():
    return [
        dict(id="x", resource="PI", bytes=1000, starts=1),
        dict(id="a", resource="RSP", work_ns=500_000, after=["x"]),
        dict(id="y", resource="PI", bytes=1000, starts=1, ordered_after=["x"], landing_after=["a"]),
        dict(id="b", resource="RSP", work_ns=500_000, after=["y"], ordered_after=["a"]),
        dict(id="cpu", resource="CPU", work_ns=2000, exclusive_cpu=True),
    ]


def bound(jobs, **more):
    prices = {"PI": {"rate_MBps": 10, "start_ns": 10_000}}
    return joint.certificate(None, [], first_token=dict(jobs=jobs, prices=prices, **more))


class FirstToken(unittest.TestCase):
    def test_floors(self):
        r = bound(prompt())
        self.assertEqual((r["resource_floor_ms"], r["ideal_order_ms"]), (1, 1))
        self.assertEqual((r["ordered_free_landings_ms"], r["ms"]), (1.11, 1.22))
        self.assertEqual(r["resources_ms"]["PI"], 0.22)
        self.assertEqual(r["resources_ms"]["CPU"], r["exclusive_cpu_ms"])

    def test_extra_starts_count_once(self):
        jobs = prompt()
        jobs[0]["ordered_starts"] = 1
        r = bound(jobs, minimum_starts={"PI": 1})
        self.assertEqual((r["resources_ms"]["PI"], r["ms"]), (0.23, 1.23))

    def test_cycle_is_refused(self):
        jobs = prompt()
        jobs[0]["after"] = ["b"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            bound(jobs)


if __name__ == "__main__":
    unittest.main()
