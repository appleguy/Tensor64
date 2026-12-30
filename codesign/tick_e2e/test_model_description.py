"""Exercise fetched dense and routed packets through the same Tick replay."""
from dataclasses import replace
import unittest

from . import joint_residency as jr, model_description as md
from . import joint_guest, joint_homes, joint_precision, section_slot_rank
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

    def test_row_contrast_keeps_issue_and_other_landings(self):
        geometry = joint_precision.Geometry(0, 2, 8192, 2048, 32, 8, 16, 8)
        domain = {
            "rows": [
                dict(windows=((0, 4096), (6144 - 256, 10240 - 256)), issues=(True,)),
                dict(windows=((0, 4096), (6144, 10240)), issues=(True,)),
                dict(windows=((0, 4096), (6144, 10240)), issues=(False,)),
                dict(windows=((0, 2048), (6144, 10240)), issues=(True,)),
                dict(windows=((0, 4096), (6144 - 256, 10240 - 256)), issues=(True,)),
            ],
            "cells": [dict(offset=16, row=i) for i in range(5)] + [dict(offset=32, row=1)],
        }
        self.assertEqual(section_slot_rank.row_contrasts(domain, (16, 0), 1,
                                                        ((0, 2048), (64, 512)), geometry),
                         (((16, 1), 2),))
        self.assertEqual(section_slot_rank.row_contrasts(domain, (16, 0), 1,
                           ((0, 2048),), geometry, excluded={(16, 1)}), ())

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

    def test_candidate_bound_dirty_prefix_changes_placement(self):
        geometry = joint_precision.Geometry(0x80400000, 1, 1 << 20, 2048, 32, 512, 16, 512)
        first, second, size = 0x80401000, 0x80402000, 1024
        windows = tuple((addr, addr + size) for addr in (first, second))
        access = joint_precision.Access

        def landing(plan):
            transfer, = plan.transfers
            return next(r for r in plan.reservations if r.id == transfer.ram)

        def trace(wave, plan, detail):
            transfer, = plan.transfers
            packet = landing(plan)
            issue = plan.witness[transfer.events["pi_issue"]]
            use = plan.witness[transfer.consumers[0]]
            yield access(issue.start, issue.end, "PI", packet.address, packet.size)
            yield access(use.start, use.start + 1, "R", first + 0x4000, 1)

        def linked_prefix(wave, plan, detail):
            yield access(0, 1, "W", landing(plan).address + 0x2000, 1)

        spec = joint_precision.Precision(
            geometry, ((first, second + size),),
            tuple((name, (window,)) for name, window in zip(("first", "second"), windows)),
            trace, {"wall": 1, "writeback": 20}, 1, ((0, 0),))
        packet = self.packets[0]
        entry, project, _, done = self.graph.events
        graph = Graph((entry, project, replace(done, prerequisites=(project.id,))), complete=True)
        model, requests = md.bind(self.doc, "dirty prefix fixture", graph, (packet,),
                                  prices={project.id: ticks(7)},
                                  services={packet.key: (ticks(20), ticks(12), ticks(1))})
        grants = {"cart": replace(self.grants["cart"], guard_before=0, guard_after=0),
                  "rdram": jr.Grant((windows[0],), guard_before=0, guard_after=0)}
        wave = joint_guest.Wave(model, requests, grants, (), jr.Policy(), frozenset(),
                                {packet.key: ticks(1)}, known=("entry",))
        programs = (joint_homes.Program("project", (), (), ((),)),)
        common = (access(0, 1, "W", second + 0x2000, 1),)
        for audit_key, occupied in (("precision", None), ("physical", ())):
            with self.subTest(selector=audit_key):
                for prefix, wanted in (((), first), (common, first), (linked_prefix, second)):
                    detail, plan = joint_homes.select(
                        wave, (), programs, precision=replace(spec, entry_contacts=prefix),
                        occupied=occupied, limit=8)
                    self.assertEqual(landing(plan).address, wanted)
                    audit = detail[audit_key]
                    rows = audit["rows"]
                    self.assertEqual(len({row["wall"] for row in rows}), 1)
                    self.assertTrue(all(row["metrics"]["D_miss"] == 1 for row in rows))
                    first_costs = {row["metrics"].get("writeback", 0)
                                   for row in rows if row["label"] == "first"}
                    self.assertEqual(first_costs, {int(prefix is linked_prefix)})
                    self.assertEqual(rows[audit["index"]]["metrics"].get("writeback", 0), 0)

    def test_packet_geometry_changes_selected_page(self):
        geometry = joint_precision.Geometry(0x80400000, 1, 1 << 20, 2048, 32, 512, 16, 512)
        first, second = 0x80401600, 0x80402000
        size = 1024

        def trace(wave, plan, detail):
            transfer, = plan.transfers
            ram, = (r for r in plan.reservations if r.id == transfer.ram)
            issue = plan.witness[transfer.events["pi_issue"]]
            yield joint_precision.Access(issue.start, issue.end, "PI", ram.address, ram.size)

        spec = joint_precision.Precision(
            geometry, ((0x80401000, 0x80402800),),
            (("first", ((first, first + size),)), ("second", ((second, second + size),))),
            trace, {"wall": 1, "PI_rows": 1}, 1, ((0, 0),))
        program = joint_homes.Program("project", (), (), ((),))
        packet = self.packets[0]
        entry, project, _, done = self.graph.events
        graph = Graph((entry, project, replace(done, prerequisites=(project.id,))), complete=True)
        for length, sectors, wanted in ((384, 1, "first"), (768, 2, "second")):
            doc = dict(self.doc, image=f"fixture-{length}")
            candidate = replace(packet, band=replace(
                packet.band, image=doc["image"], sd_sectors=sectors,
                pi_bytes=length, valid_bytes=length, pi_offset=0))
            md.layout(doc, (candidate,), sectors * 512)
            model, requests = md.bind(doc, "page fixture", graph, (candidate,),
                                      prices={project.id: ticks(7)},
                                      services={packet.key: (ticks(20), ticks(12), ticks(1))})
            grants = {"cart": replace(self.grants["cart"], guard_before=0, guard_after=0),
                      "rdram": jr.Grant(((first, first + size),), guard_before=0, guard_after=0)}
            wave = joint_guest.Wave(model, requests, grants, (), jr.Policy(), frozenset(),
                                    {packet.key: ticks(1)},
                                    known=("entry",))
            detail, plan = joint_homes.select(wave, (), (program,), precision=spec, limit=2)
            selected = detail["precision"]["rows"][detail["precision"]["index"]]
            self.assertEqual(selected["label"], wanted)
            self.assertEqual(plan.traffic.pi_bytes, length)
