"""Exercise staged importer output on real graphs and a small routed model."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

from codesign.event_sim.model_graph import describe_graph, keras_graph, load_description, onnx_graph
from codesign.tick_e2e import cpsat, joint_residency as jr, model_description as md
from codesign.tick_e2e.event_ir import Event, FixedPointFormat, IncompleteGraphError, Lease
from codesign.tick_e2e.graph_description import Call, Endpoint, GraphDescription, InputUse, ValueRef, ValueSpec
from codesign.tick_e2e.inventory import Quantity

WORKSPACE = Path(__file__).resolve().parents[3]
L1 = WORKSPACE / "codesign/l1-20261211"


def ticks(value):
    return Quantity(value, "cp0_tick", "synthetic", "graph ingestion test")


def executions_for(description):
    return {call.id: md.CallExecution(Event(call.id, call.operation, (), ("cpu",),
                                            "test", service_ref=call.operation), ticks(3))
            for call in description.calls if call.role == "operator"}


def schedule(workload):
    solved = cpsat.solve(workload.graph, {}, event_prices=workload.event_prices,
                        time_limit_seconds=4)
    if solved.witness is None:
        raise AssertionError(f"solver produced no witness: {solved.status}")
    return workload.replay(witness=solved.witness)


class ImportTest(unittest.TestCase):
    def test_real_n1_keras(self):
        for arm in ("ctrl", "keep8", "passbias"):
            with self.subTest(arm=arm):
                path = L1 / f"lead/stack-20261219/evidence/v1/{arm}.keras.json"
                description = load_description(path)
                core = [call for call in description.calls if call.owner == "core_A"]
                self.assertEqual([call.id for call in core], ["core_A@0", "core_A@1", "core_A@2"])
                self.assertEqual([call.visit for call in core], [0, 1, 2])
                self.assertIn(ValueRef("core_E@0", 0), [item.value for item in core[1].inputs])
                self.assertEqual(len(description.outputs), 2)
                self.assertEqual(sum(len(call.inputs) for call in description.calls),
                                 108 if arm == "keep8" else 98)
                if arm == "keep8":
                    self.assertIn("core_A@0", {use.value.call for use in core[2].inputs})
                workload = md.bind_graph(description, arm, executions=executions_for(description))
                receipt = schedule(workload)
                self.assertEqual(receipt["timing_source"], "verified_solver_witness")
                self.assertEqual(len(receipt["timeline"]), len(description.calls) + 2)
                json.dumps(receipt)

    def test_real_flat_onnx(self):
        description = load_description(L1 / "semantics/l1-onnx-r1-f128-2b-20261212/r1.onnx")
        operators = [call for call in description.calls if call.role == "operator"]
        self.assertEqual(len(operators), 4528)
        self.assertEqual(description.opsets[""], 23)
        constants = {call.id for call in description.calls if call.role == "initializer"}
        self.assertTrue(any(value.ref.call in constants and value.dtype is not None
                            and value.shape is not None for value in description.values))
        workload = md.bind_graph(description, "archive", executions=executions_for(description))
        # The archived network exercises replay at scale. The small real export
        # below also exercises the solver using the same entry point.
        self.assertEqual(workload.replay()["makespan_ticks"], 4528 * 3)
        path = (L1 / "semantics/onnx-python-20261212/onnx/backend/test/data"
                / "pytorch-converted/test_Linear/model.onnx")
        small = load_description(path)
        receipt = schedule(md.bind_graph(small, "torch-linear", executions=executions_for(small)))
        self.assertGreater(receipt["makespan_ticks"], 0)

    def test_onnx_duplicate_uses_and_input_initializer(self):
        from onnx import TensorProto as T, helper as h

        x = h.make_tensor_value_info("x", T.FLOAT, ["batch", 2])
        w = h.make_tensor_value_info("w", T.FLOAT, [2, 2])
        y = h.make_tensor_value_info("y", T.FLOAT, ["batch", 2])
        weight = h.make_tensor("w", T.FLOAT, [2, 2], [1, 0, 0, 1])
        matmul = h.make_node("MatMul", ["x", "w"], ["z"], name="duplicated_name")
        add = h.make_node("Add", ["z", "z"], ["y"], name="duplicated_name")
        model = h.make_model(h.make_graph([matmul, add], "flat", [x, w], [y], [weight]))
        annotation = model.graph.quantization_annotation.add(tensor_name="w")
        annotation.quant_parameter_tensor_names.add(key="SCALE_TENSOR", value="scale")
        model.graph.initializer.append(h.make_tensor("scale", T.FLOAT, [], [0.25]))
        description = describe_graph(onnx_graph(model))
        weight_value = next(value for value in description.values if value.name == "w")
        self.assertEqual(weight_value.quantization, (("SCALE_TENSOR", "scale"),))
        self.assertEqual(description.inputs[1], Endpoint("w", ValueRef("value:w")))
        self.assertEqual(next(call.role for call in description.calls if call.id == "value:w"), "initializer")
        workload = md.bind_graph(description, "duplicate", executions=executions_for(description))
        self.assertEqual([operand["slot"] for operand in workload.bindings["op:1"]["operands"]], [(0,), (1,)])
        self.assertEqual([operand["shape"] for operand in workload.bindings["op:1"]["operands"]],
                         [("batch", 2), ("batch", 2)])
        self.assertEqual(next(event.prerequisites for event in workload.graph.events if event.id == "op:1"), ("op:0",))

    def test_keras_keeps_interleaved_input_order(self):
        def tensor(source):
            return {"class_name": "__keras_tensor__", "config":
                    {"keras_history": [source, 0, 0], "shape": [None, 3], "dtype": "float32"}}

        layers = [dict(name=name, class_name="InputLayer", config={}) for name in ("x", "y")]
        layers.append(dict(name="join", class_name="Join", config={}, inbound_nodes=[
            {"args": [tensor("x"), tensor("y"), tensor("x")], "kwargs": {"visit": 7}}]))
        description = describe_graph(keras_graph({"class_name": "Functional", "config": {
            "name": "interleaved", "layers": layers, "input_layers": [["x", 0, 0], ["y", 0, 0]],
            "output_layers": ["join", 0, 0],
        }}))
        call = description.calls[-1]
        self.assertEqual(tuple(use.value.call for use in call.inputs), ("x@0", "y@0", "x@0"))
        self.assertEqual(call.attributes["visit"], 7)


class RoutedTest(unittest.TestCase):
    def setUp(self):
        def call(id, op, owner, inputs=(), **metadata):
            return Call(id, op, owner, tuple(InputUse(ValueRef(v), (i,)) for i, v in enumerate(inputs)),
                        **metadata)

        calls = (call("x", "Input", "x", role="input"),
                 call("route", "Rank", "gate", ("x",)),
                 call("expertA", "Projection", "layer", ("x",), visit=0),
                 call("expertB", "Projection", "layer", ("x", "expertA"), visit=1),
                 call("join", "Fold", "out", ("expertA", "expertB")))
        self.description = GraphDescription(
            "switch", "generic", calls,
            tuple(ValueSpec(ValueRef(c.id), shape=(3, 7), dtype="int16") for c in calls),
            (Endpoint("x", ValueRef("x")),), (Endpoint("y", ValueRef("join")),))
        self.executions = executions_for(self.description)
        self.lease = Lease("history", 7, md.GRAPH_ENTRY, md.GRAPH_BOUNDARY)
        self.fixed = FixedPointFormat(True, 12, 8, 0, "nearest_ties_even", "saturate")
        for key, changes in (("expertA", {"writes": ("history@7",)}),
                             ("expertB", {"reads": ("history@7",)})):
            work = self.executions[key]
            self.executions[key] = replace(work, event=replace(work.event, fixed_point=self.fixed, **changes))
        self.route = md.RouteSelection("route", (4, 1), (("expertA", 1), ("expertB", 4)))
        self.doc = dict(schema="tick-model-v1", architecture="generic-switch", image="fixture",
                        layers=2, routing="moe", experts=5, top_k=2)

    def bind(self):
        return md.bind_graph(self.description, "switch", executions=self.executions,
                             leases=(self.lease,), routes=(self.route,))

    def test_structural_binding_reports_unknown_dispatch_separately(self):
        unbound = md.describe_graph(self.description, routers=("route",), leases=(self.lease,))
        self.assertEqual(unbound.unresolved_dispatch, ("route",))
        self.assertEqual(unbound.missing["expertA"], ("kernel", "price"))
        self.assertNotIn("x", unbound.missing)
        self.assertNotIn("dispatch", unbound.bindings["route"])
        self.assertEqual(unbound.graph.leases, (self.lease,))
        self.assertTrue(all(event.service_ref is None for event in unbound.graph.events))
        with self.assertRaises(IncompleteGraphError):
            unbound.graph.bind_services({})

        observed = md.describe_graph(self.description, routes=(self.route,), routers=("route",))
        self.assertEqual(observed.unresolved_dispatch, ())
        self.assertEqual(observed.missing, unbound.missing)
        strict = self.bind()
        self.assertEqual(observed.bindings, strict.bindings)
        self.assertEqual([(e.id, e.prerequisites) for e in observed.graph.events],
                         [(e.id, e.prerequisites) for e in strict.graph.events])
        self.assertIn("route", next(e.prerequisites for e in observed.graph.events if e.id == "expertA"))

    def test_observed_router_state_precision_and_packet_placement(self):
        workload = self.bind()
        packet = md.Packet("band1", jr.Band("band1", "fixture", 1, 1, "mixed", 0, 0, 2000,
                                         1, 384, 368, 16), 0, ("expertA",), "route")
        model, requests = md.bind(self.doc, workload.identity, workload.graph, (packet,),
                                 prices=workload.event_prices, bindings=workload.bindings,
                                 services={packet.key: (ticks(20), ticks(12), ticks(1))})
        grants = {"cart": jr.Grant(((0x1000, 0x2000),)), "rdram": jr.Grant(((0x80401000, 0x80402000),))}
        plan = jr.plan_decision(model.graph, model.event_prices, requests, grants,
                                entry=md.GRAPH_ENTRY, boundary=md.GRAPH_BOUNDARY,
                                decision=model.identity, known=("route",))
        receipt = replace(model, graph=plan.graph, event_prices=plan.event_prices,
                          bindings={**plan.bindings, **model.bindings}).replay(witness=plan.witness)
        self.assertEqual(receipt["makespan_ticks"], jr.verify_plan(plan, grants))
        self.assertLessEqual(plan.witness["route"].end, plan.witness["band1.sd_issue"].start)
        events = {event.id: event for event in plan.graph.events}
        self.assertEqual(events["expertA"].fixed_point, self.fixed)
        self.assertIn("history@7", events["expertB"].reads)
        self.assertIn(self.lease, plan.graph.leases)
        self.assertEqual(model.bindings["route"]["dispatch"]["experts"], (4, 1))
        self.assertEqual(model.bindings["expertA"]["route_selections"][0]["rank"], 1)
        self.assertEqual(model.bindings["expertB"]["call"]["visit"], 1)
        self.assertNotIn("model_inputs", workload.bindings["expertA"])
        for invalid in (replace(packet, known_after=md.GRAPH_ENTRY),
                        replace(packet, band=replace(packet.band, expert=4))):
            with self.assertRaisesRegex(ValueError, "differs from observed dispatch"):
                md.bind(self.doc, workload.identity, workload.graph, (invalid,),
                        prices=workload.event_prices, bindings=workload.bindings,
                        services={packet.key: (ticks(20), ticks(12), ticks(1))})

    def test_reject_missing_execution_unobserved_consumer_and_invalid_state(self):
        executions = dict(self.executions)
        del executions["join"]
        with self.assertRaisesRegex(ValueError, "execution domain"):
            md.bind_graph(self.description, "missing", executions=executions)
        self.route = replace(self.route, experts=(4, 0))
        with self.assertRaisesRegex(ValueError, "invalid observed route"):
            self.bind()
        self.route = replace(self.route, experts=(4, 1))
        self.lease = replace(self.lease, release="expertA")
        with self.assertRaisesRegex(ValueError, "access outside lease lifetime"):
            self.bind()
