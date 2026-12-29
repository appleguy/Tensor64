import unittest

from .event_ir import Event, Graph
from .inventory import Quantity
from .verify_schedule import Interval
from .workload import run


def ticks(value):
    return Quantity(value, "cp0_tick", "test", "fixture")


class WorkloadTest(unittest.TestCase):
    def test_solver_witness_preserves_verified_issue_order(self):
        graph = Graph((
            Event("a", "move", (), ("pi",), "test", "shared"),
            Event("b", "move", (), ("pi",), "test", "shared"),
        ), complete=True)
        prices = {"a": ticks(3), "b": ticks(2)}
        witness = {"a": Interval(4, 7), "b": Interval(0, 2)}
        result = run(graph, prices, identity="test", witness=witness)
        self.assertEqual([row["event_id"] for row in result["timeline"]], ["b", "a"])
        self.assertEqual(result["makespan_ticks"], 7)
        self.assertEqual(result["attribution"]["move"]["scheduled_wait_ticks"], 4)
        with self.assertRaisesRegex(ValueError, "resource overlap"):
            run(graph, prices, identity="test",
                witness={"a": Interval(0, 3), "b": Interval(1, 3)})

    def test_preempted_event_counts_as_one_call(self):
        graph = Graph((
            Event("cpu", "work", (), ("cpu",), "test", "work", interruptible_at=(1,)),
            Event("pi", "move", (), ("pi",), "test", "move"),
            Event("irq", "interrupt", ("pi",), ("cpu",), "test", "irq",
                  kind="isr", triggered_by="pi", priority=1),
        ), complete=True)
        result = run(graph, {"cpu": ticks(100), "pi": ticks(30), "irq": ticks(20)},
                     identity="test")
        self.assertEqual(result["attribution"]["work"],
                         {"calls": 1, "bytes": 0, "service_ticks": 100,
                          "resource_wait_ticks": 0, "preempted_ticks": 20})


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
