"""Price bound instruction streams through the ordinary multi-resource graph."""
from dataclasses import replace
import unittest

from codesign.pipeline.cpu import CPUInstruction
from codesign.pipeline.rsp import bind_stream
from .event_ir import Event, Graph
from .inventory import Quantity
from .pipeline_prices import CPUTrace, MeasuredService, RSPTrace, bind_pipeline, bind_services
from .spec import UnpricedService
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

    def test_measured_service_overrides_linked_model_without_charging_wait_twice(self):
        measured = MeasuredService("selected-rom", "dot", ("rsp",), "physical bracket", 45, 54, 33)
        binding = bind_services(self.base, build_id="selected-rom", measured={"dot": measured},
                                traces={"dot": self.dot, "fold": self.fold})
        self.assertEqual(binding.coverage["dot"]["service"], "measured")
        self.assertEqual(binding.coverage["dot"]["observed_wait_ticks"], 12)
        self.assertEqual(binding.coverage["read"]["service"], "inherited")
        self.assertEqual(binding.coverage["fold"]["service"], "linked_model")
        self.assertIsNone(binding.coverage["fold"]["observed_wait_ticks"])
        self.assertEqual(binding.workload.replay()["makespan_ticks"],
                         33 + 9 + binding.coverage["fold"]["service_ticks"])

    def test_build_clock_and_scope_mismatch(self):
        sample = MeasuredService("selected-rom", "dot", ("rsp",), "physical bracket", 45, 54, 33)
        for bad in (replace(sample, build_id="other"), replace(sample, clock="rsp_cycle"),
                    replace(sample, resources=("cpu",)), replace(sample, operation="fold"),
                    replace(sample, ready=46)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bind_services(self.base, build_id="selected-rom", measured={"dot": bad}, traces={})

    def test_missing_service_is_visible_and_never_becomes_free(self):
        binding = bind_services(self.base, build_id="selected-rom", measured={}, traces={})
        self.assertEqual(binding.coverage["dot"]["service"], "missing")
        self.assertIsNone(binding.coverage["dot"]["service_ticks"])
        with self.assertRaises(UnpricedService):
            binding.workload.replay()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
