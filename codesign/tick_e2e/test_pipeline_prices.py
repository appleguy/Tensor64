"""Price bound instruction streams through the ordinary multi-resource graph."""
import unittest

from codesign.pipeline.cpu import CPUInstruction
from codesign.pipeline.rsp import bind_stream
from .event_ir import Event, Graph
from .inventory import Quantity
from .pipeline_prices import CPUTrace, RSPTrace, bind_pipeline
from .workload import ModelWorkload


class TestBinding(unittest.TestCase):
    def setUp(self):
        graph = Graph((
            Event("read", "move", (), ("pi",), "fixture", "pi"),
            Event("dot", "dot", ("read",), ("rsp",), "fixture", "kernel"),
            Event("fold", "sum", ("dot",), ("cpu",), "fixture", "fold"),
        ), complete=True)
        pi = Quantity(33, "cp0_tick", "HOST", "fixture")
        self.base = ModelWorkload(graph, {"read": pi}, "fixture", {})
        self.dot = RSPTrace("linked BREAK", bind_stream(bytes.fromhex("0000000d"), [0]))
        self.fold = CPUTrace("load", (CPUInstruction(0x80000400, "load", address=0x80000200),))

    def test_one_price_per_instruction_stream(self):
        bound = bind_pipeline(self.base, {"dot": self.dot, "fold": self.fold})
        self.assertEqual(bound.event_prices["read"], self.base.event_prices["read"])
        self.assertEqual(bound.event_prices["dot"].value, (3*self.dot.estimate()[0]+3)//4)
        self.assertEqual(bound.event_prices["fold"].value, (self.fold.estimate()[0]+1)//2)
        self.assertEqual(bound.bindings["dot"]["pipeline"]["instructions"], 1)
        self.assertRaises(ValueError, bind_pipeline, bound, {"dot": self.dot})

    def test_wrong_owner(self):
        for action, trace in (("read", self.dot), ("dot", self.fold), ("fold", self.dot)):
            self.assertRaises(ValueError, bind_pipeline, self.base, {action: trace})

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
