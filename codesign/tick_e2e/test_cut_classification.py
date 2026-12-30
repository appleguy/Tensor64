"""A second verified graph with explicit ordering, coverage and unknown work."""
from types import SimpleNamespace
import unittest

from codesign.tick_e2e.whole_token import classify_cuts as classify
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.verify_schedule import Interval, verify_schedule
from codesign.tick_e2e.workload import ModelWorkload


class CutTest(unittest.TestCase):
    def setUp(self):
        # Meaning comes from the contract. Deliberately give an unknown cut
        # a plausible ordering name and a paid cut a misleading operation.
        events = (
            Event("a", "work", (), ("cpu",), "other-graph", "a"),
            Event("b", "drain", ("a",), (), "other-graph"),
            Event("c", "callback", ("b",), (), "other-graph"),
            Event("d", "check", ("c",), (), "other-graph"),
            Event("e", "ordering", ("d",), ("cpu",), "other-graph", "e"),
        )
        prices = {k: Quantity(3, "cp0_tick", "test", "constructed witness") for k in "ae"}
        self.token = SimpleNamespace(model=ModelWorkload(Graph(events, complete=True), prices, "other", {}),
                                     witness={k: Interval(*t) for k, t in zip(
                                         "abcde", [(0,3), (3,3), (3,3), (3,3), (3,6)], strict=True)})
        self.assertEqual(verify_schedule(self.token.model.graph, prices, self.token.witness), 6)

    def test_classifications(self):
        out = classify(self.token, "bcde", ordering=("d",), covered_by={"c": ("a",)})
        self.assertEqual([out[k]["status"] for k in "bcde"], ["unknown", "paid", "ordering", "paid"])
        self.assertEqual(out["c"]["owners"], ("a",))
        self.assertEqual(out["e"]["owners"], ("e",))
        self.assertEqual(out["c"]["evidence"], ("test",))

    def test_rejects_false_claims(self):
        for keys, options in (("b", {"covered_by":{"b":("c",)}}),
                              ("b", {"covered_by":{"b":("a","a")}}),
                              ("b", {"ordering":("b",), "covered_by":{"b":("a",)}}),
                              ("e", {"ordering":("e",)}), ("bb", {}), ("x", {})):
            with self.subTest(keys=keys, options=options), self.assertRaises(ValueError):
                classify(self.token, keys, **options)


if __name__ == "__main__":
    unittest.main()

# order-audit · Codex GPT-6 · 01a2c575-c161-7673-b1fd-352e43d383dd
