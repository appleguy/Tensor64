"""Exercise the public workload and attribution interface without external traces."""
import json
import unittest

from .attribution import attribute_workload
from .event_ir import Event, Graph
from .inventory import Quantity
from .verify_schedule import Interval
from .workload import run


class AttributionTest(unittest.TestCase):
    def setUp(self):
        # One transfer owns two resources. Another operation runs on the RSP.
        self.graph = Graph((
            Event("move", "move", (), ("cart", "pi"), "test", "move"),
            Event("dot", "project", (), ("rsp",), "test", "dot"),
            Event("use", "project", ("move", "dot"), ("rsp",), "test", "use"),
        ), complete=True)
        self.prices = {k: Quantity(n, "cp0_tick", "test", "fixture")
                       for k, n in (("move", 6), ("dot", 2), ("use", 1))}

    def test_scheduled_gap_and_distinct_work(self):
        schedule = {"move": Interval(0, 6), "dot": Interval(2, 4), "use": Interval(8, 9)}
        result = run(self.graph, self.prices, identity="test", witness=schedule)
        report = attribute_workload(json.loads(json.dumps(result)))
        self.assertEqual(report["wall"], 9)
        self.assertEqual(report["work_union"], 7)
        self.assertEqual(report["multi_rail"], 6)
        self.assertEqual(report["overlap"], 2)
        rsp = report["resources"]["rsp"]
        self.assertEqual(rsp["ticks"], dict(work=3, blocked=2, eligible_idle=4, unknown=0))
        self.assertEqual(report["events"]["use"]["waits"][0]["reason"], "scheduled_wait")
        self.assertEqual(report["events"]["use"]["predecessor"], "move")

    def test_observations_do_not_inherit_replay_work(self):
        result = run(self.graph, self.prices, identity="test")
        sample = dict(event_id="move", kind="work", start=0, end=6, clock="observed")
        rows = [dict(sample, resource=r) for r in ("cart", "pi")]
        rows.append(dict(sample, resource="rsp", event_id="dot", clock="foreign"))
        report = attribute_workload(result, observations=rows, window=(0, 9), clock="observed")
        self.assertEqual(report["multi_rail"], 6)
        self.assertEqual(report["overlap"], 0)
        self.assertEqual(report["resources"]["rsp"]["ticks"]["unknown"], 9)
        self.assertEqual(report["unresolved"][0]["reason"], "unmatched_clock")


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79
