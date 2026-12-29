"""Exercise fetched dense and routed packets through the same Tick replay."""
from dataclasses import replace
import unittest

from . import joint_residency as jr, model_description as md
from .event_ir import Event, Graph
from .inventory import Quantity
from .workload import ModelWorkload


def ticks(value):
    return Quantity(value, "cp0_tick", "synthetic", "model description fixture")


class ModelDescriptionTests(unittest.TestCase):
    def setUp(self):
        self.doc = dict(schema="tick-model-v1", architecture="dense-fixture", image="fixture",
                        layers=2, routing="dense", experts=0, top_k=0)
        self.graph = Graph((
            Event("entry", "entry", (), (), "fixture"),
            Event("project0", "project", ("entry",), ("rsp",), "fixture", service_ref="project"),
            Event("project1", "project", ("project0",), ("rsp",), "fixture", service_ref="project"),
            Event("done", "boundary", ("project1",), (), "fixture"),
        ), complete=True)
        self.packets = (
            md.Packet("q", jr.Band("q", "fixture", 0, None, "q", 0, 0, 2000,
                                   1, 384, 368, 16), 0, ("project0",), "entry"),
            md.Packet("down", jr.Band("down", "fixture", 1, None, "down", 0, 512, 2001,
                                      2, 896, 872), 0, ("project1",), "entry"),
        )
        self.grants = {"cart": jr.Grant(((0x1000, 0x2000),)),
                       "rdram": jr.Grant(((0x80401000, 0x80402000),))}

    def bind(self, doc, packets):
        return md.bind(doc, "slice", self.graph, packets,
                       prices={"project0": ticks(7), "project1": ticks(11)},
                       services={p.key: (ticks(20), ticks(12), ticks(1)) for p in packets})

    def test_dense_and_mixed_geometry_replay(self):
        shared, down = self.packets
        routed = replace(down, band=replace(down.band, expert=2))
        moe = dict(self.doc, architecture="mixed-fixture", routing="moe", experts=3, top_k=1)
        for doc, packets in ((self.doc, self.packets), (moe, (shared, routed))):
            with self.subTest(architecture=doc["architecture"]):
                model, requests = self.bind(doc, packets)
                plan = jr.plan_decision(
                    model.graph, model.event_prices, requests, self.grants,
                    entry="entry", boundary="done", decision=model.identity, known=("entry",),
                    policy=jr.Policy(mode="fixed", keep=(("cart", shared.band.id),)),
                )
                replay = ModelWorkload(plan.graph, plan.event_prices, model.identity,
                                       {**plan.bindings, **model.bindings}).replay(witness=plan.witness)
                self.assertEqual(jr.verify_plan(plan, self.grants), replay["makespan_ticks"])
                self.assertEqual(replay["attribution"]["sd.fill"]["bytes"], 1536)
                self.assertEqual(replay["attribution"]["pi.transfer"]["bytes"], 1280)
                self.assertEqual(plan.traffic.valid_bytes, 1240)
                self.assertIsNone(plan.next_carry[0].band.expert)
                self.assertEqual(plan.transfers[1].band.expert, packets[1].band.expert)

    def test_fetched_packet_dimensions(self):
        packet = self.packets[0]
        moe = dict(self.doc, routing="moe", experts=3, top_k=1)
        for doc, changes in ((self.doc, {"expert": 0}), (moe, {"expert": 3}),
                             (self.doc, {"layer": 2})):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "outside model"):
                self.bind(doc, (replace(packet, band=replace(packet.band, **changes)),))
        for expert in (-1, False, 0.0):
            with self.subTest(expert=expert), self.assertRaisesRegex(ValueError, "invalid packed band"):
                replace(packet.band, expert=expert)
