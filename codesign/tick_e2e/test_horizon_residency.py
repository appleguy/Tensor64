"""Exercise the canonical Tick optimizer and independent checker on a small horizon."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from codesign.event_sim import v8_resident_wave as v8
from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import ModelWorkload, run

from codesign.tick_e2e import horizon_residency as horizon
from codesign.tick_e2e.test_joint_residency import A, B, C, GRANTS, eviction_case, ticks
from codesign.tick_e2e.verify_schedule import Interval


def toy(wave, policy, planner, *, dense=False):
    route = Event("route", "route", ("entry",), ("cpu",), "fixture", "route")
    events = [Event("entry", "entry", (), (), "fixture"), route]
    prices = {"route": ticks(70)}
    requests = []
    previous = "route"
    for i, band in enumerate(wave):
        use = f"use{i}"
        events.append(Event(use, "project", (previous,), ("rsp",), "fixture", use))
        prices[use] = ticks(5)
        requests.append(jr.Request(f"req{i}", band, "entry" if dense and i == 0 else "route",
                                   (use,), ticks(80), ticks(12), ticks(1)))
        previous = use
    events.append(Event("done", "done", (previous,), (), "fixture"))
    return planner(Graph(tuple(events), complete=True), prices, requests, GRANTS,
                   entry="entry", boundary="done", decision="toy", known=("entry", "route"),
                   policy=policy, budget=jr.Budget(seconds_per_candidate=0.75))


class HorizonTests(unittest.TestCase):
    def test_ordinary_carry_identity_and_exclusion(self):
        group = dict(id="head", role="head", kind="dense", requests=[
            dict(file_offset=512, lba=4097, sectors=1, pi_bytes=512, valid_bytes=448),
        ])
        band = v8.bind_ordinary_band(group, group["requests"][0], ordinal=0, image=A.image)
        grants = {space: jr.Grant(((base, base + 1024),), guard_before=0, guard_after=0)
                  for space, base in (("cart", 0x12000200), ("rdram", 0x80401000))}
        cargo = jr.Resident("cart", band, 0x12000200, "old.lease", "old.ready")
        args = dict(decision="ordinary", image=A.image, grants=grants,
                    price=lambda *_: ticks(5), policy=jr.Policy(mode="fixed"))
        with self.assertRaisesRegex(ValueError, "backing changed"):
            v8.solve_ordinary((group,), carry=(replace(cargo, band=replace(band, lba=4098)),),
                              **args)
        other = replace(cargo, band=replace(band, id="other"))
        with self.assertRaisesRegex(ValueError, "requires a grant exclusion"):
            v8.solve_ordinary((group,), carry=(other,), **args)
        protected = {**grants, "cart": replace(grants["cart"], exclusions=((0x12000200, 0x12000400),))}
        plan, output = v8.solve_ordinary((group,), carry=(other,), **{**args, "grants": protected})
        self.assertEqual(plan.traffic.sd_bytes, 512)
        self.assertEqual(output["landing_count"], 1)
        self.assertEqual(output["placements"][plan.transfers[0].cart]["offset"], 512)
        self.assertEqual(output["landing_bases"], [0x80401000])
        unknown = jr.ScheduleResult("UNKNOWN", None, None, None, False)
        with patch.object(horizon, "_solve", return_value=unknown):
            plan, output = v8.solve_ordinary((group,), carry=(cargo,), **args)
        self.assertEqual(plan.traffic.sd_bytes, 0)
        self.assertTrue(output["serial_fallback"])
        horizon.verify_plan(plan, grants, carry=(cargo,))

    def test_ordinary_posts_only_after_previous_restore(self):
        group = dict(id="head", role="head", kind="dense", layer=-1, requests=[
            dict(file_offset=512*i, lba=4096+i, sectors=1, pi_bytes=512, valid_bytes=448)
            for i in range(2)
        ])
        grants = {space: jr.Grant(((base, base + 1024),), guard_before=0, guard_after=0)
                  for space, base in (("cart", 0x12000200), ("rdram", 0x80401000))}
        plan, _ = v8.solve_ordinary((group,), decision="two", image=A.image, grants=grants,
                                    price=lambda *_: ticks(5), policy=jr.Policy(mode="fixed"))
        first, second = plan.transfers
        restore = plan.witness[first.events["pi_join"]].end
        self.assertLessEqual(restore, plan.witness[second.events["sd_issue"]].start)
        self.assertLessEqual(restore, plan.witness[second.events["pi_issue"]].start)

    def test_changed_projection_geometry_uses_shared_plan(self):
        geometry = (v8.ProjectionGeometry(5, "gate", 48, 128, 32),)
        prefix = 5 << 20
        entries = {
            prefix: (1, 448, 512, 128, 32, 1),
            prefix | 32: (2, 224, 512, 128, 16, 1),
        }
        records = v8.bind_expert_bands(entries, image=A.image,
                                       sector_lba=lambda sector, count: sector + 4096,
                                       geometry=geometry)[0, 0]
        grants = {**GRANTS, "rdram": jr.Grant(((0x80401000, 0x80401400),), align=16)}
        plan, bindings = v8.solve_wave(
            records, {3: (0,)}, decision="tail_rows", layer=0, grants=grants,
            price=lambda *_: ticks(5), planner=horizon.plan_serial_decision,
        )
        horizon.verify_plan(plan, grants)
        report = ModelWorkload(plan.graph, plan.event_prices, "tail_rows", bindings).replay(
            witness=plan.witness, resource_attribution=True)
        self.assertEqual(plan.traffic.sd_bytes, 1024)
        self.assertEqual(plan.traffic.pi_bytes, 1024)
        self.assertEqual(plan.traffic.valid_bytes, 672)
        self.assertEqual([row["binding"]["rows"] for row in report["timeline"]
                          if row["event_id"].endswith(".use")], [32, 16])

    def test_solver_limit_is_not_infeasibility(self):
        unknown = jr.ScheduleResult("UNKNOWN", None, None, None, False)
        for module, name in ((horizon, "_solve"), (jr, "solve")):
            with self.subTest(solver=name):
                with patch.object(module, name, return_value=unknown):
                    with self.assertRaisesRegex(jr.SearchIncomplete, "UNKNOWN"):
                        toy((A,), jr.Policy(), module.plan_decision)
                with patch.object(module, name, return_value=replace(unknown, status="INFEASIBLE")):
                    with self.assertRaises(jr.NoFeasiblePlan):
                        toy((A,), jr.Policy(), module.plan_decision)
                solve = getattr(module, name)
                outcomes = iter([unknown])
                def limited(*args, **kwargs):
                    return next(outcomes, None) or solve(*args, **kwargs)
                with patch.object(module, name, side_effect=limited):
                    result = toy((A,), jr.Policy(), module.plan_decision)
                    self.assertEqual(result.to_dict()["candidates_unknown"], 1)
                    self.assertGreater(result.candidates_tried, 1)

    def test_choice_beats_frequency(self):
        policy = jr.Policy(observed=((A.id, 80), (B.id, 1)), max_resident_units=1)
        old = toy((A, B, B), policy, jr.plan_decision)
        new = toy((A, B, B), policy, horizon.plan_decision)
        self.assertEqual([r.band for r in old.next_carry], [A])
        self.assertEqual([r.band for r in new.next_carry], [B])
        self.assertEqual((old.traffic.sd_calls, new.traffic.sd_calls), (3, 2))
        self.assertLess(new.result.makespan, old.result.makespan)

    def test_dense_early_and_future_unknown(self):
        policy = jr.Policy(max_resident_units=1)
        def current(tape):
            return toy(tape[0], policy, horizon.plan_decision, dense=True)
        original = current(((A, B), (C,)))
        changed = current(((A, B), (A,)))
        self.assertEqual(original.next_carry, changed.next_carry)
        self.assertEqual(original.transfers, changed.transfers)
        self.assertEqual(original.result.placement, changed.result.placement)
        self.assertLess(original.witness["req0.sd_issue"].start, original.witness["route"].end)
        self.assertGreaterEqual(original.witness["req1.sd_issue"].start,
                                original.witness["route"].end)
        with self.assertRaisesRegex(ValueError, "unobserved"):
            toy((A, B), policy, lambda *a, **k: horizon.plan_decision(
                *a, **{**k, "known": ("entry",)}), dense=True)

    def test_address_domains_enforce_exclusions_and_guards(self):
        with patch.dict(GRANTS, {"cart": jr.Grant(((0x1000, 0x1424), (0x2000, 0x2100)),
                                                 exclusions=((0x1000, 0x1210),))}):
            plan = toy((A,), jr.Policy(mode="fixed"), horizon.plan_decision)
            reservation = next(r for r in plan.reservations if r.space == "cart")
            self.assertEqual(reservation.address, 0x1220)
            horizon.verify_plan(plan, GRANTS)
            without_space = dict(GRANTS, cart=replace(GRANTS["cart"], windows=((0x2000, 0x2100),)))
            with self.assertRaisesRegex(ValueError, "invalid physical reservation"):
                horizon.verify_plan(plan, without_space)

    def test_last_use_and_checker(self):
        with patch.object(jr, "plan_decision", horizon.plan_decision):
            grants, seed, plan = eviction_case()
        old = next(r for r in plan.reservations if r.id in plan.evictions)
        new = next(r for r in plan.reservations if r.retained and r.space == "cart")
        self.assertIn(old.release, next(e.prerequisites for e in plan.graph.events
                                        if e.id == new.acquire))
        self.assertEqual(old.range, new.range)
        self.assertLess(plan.witness[old.release].end, plan.witness[new.acquire].start)
        horizon.verify_plan(plan, grants, carry=seed.next_carry)
        ram = {r.id: r for r in plan.reservations if r.space == "rdram"}
        first, second = (ram[t.ram] for t in plan.transfers)
        consumer = plan.transfers[0].consumers[-1]
        self.assertLessEqual(plan.witness[consumer].end, plan.witness[first.release].start)
        self.assertLess(plan.witness[first.release].end, plan.witness[second.acquire].start)
        broken = dict(plan.witness)
        start = broken[old.release].end
        span = broken[new.acquire]
        broken[new.acquire] = Interval(start, start + span.end - span.start)
        with self.assertRaisesRegex(ValueError, "timed live address alias"):
            horizon.verify_plan(replace(plan, result=replace(plan.result, witness=broken)),
                                grants, carry=seed.next_carry)


def compare_v8(path):
    dump = json.loads(path.read_text())
    records = [v8.ExpertBand(jr.Band(**r["band"]), r["rows"], r["cols"], r["format"])
               for r in dump["bands"]]
    grants = {s: jr.Grant(**g) for s, g in dump["grants"].items()}
    seed = dump["seed"]["plan"]
    recorded = dump["varying"]["plan"]
    carry = tuple(jr.Resident(**{**r, "band": jr.Band(**r["band"]),
                                 "guarded_range": tuple(r["guarded_range"])})
                  for r in seed["next_carry"])
    price_table = {}
    for plan in (seed, recorded):
        for t in plan["transfers"]:
            key = t["band"]["id"]
            for kind, event in [(k, t["events"].get(e)) for k, e in
                                (("sd", "sd_issue"), ("pi", "pi_issue"), ("join", "pi_join"))]:
                if event in plan["event_prices"]:
                    price_table[key, kind] = Quantity(**plan["event_prices"][event])
            price_table[key, "project"] = Quantity(**plan["event_prices"][t["consumers"][0]])
    route = dump["routes"][-1]
    policy = jr.Policy(observed=((records[0].band.id, 1), (records[1].band.id, 2)),
                       max_resident_units=1)
    args = dict(decision="decode_compare", layer=route["layer"], grants=grants,
                price=lambda op, rec, _: price_table[rec.band.id, op], carry=carry,
                policy=policy, budget=jr.Budget(seconds_per_candidate=0.75))
    out = {}
    for name, planner in (("frequency", jr.plan_decision), ("horizon", horizon.plan_decision)):
        plan, binds = v8.solve_wave(records, {route["position"]: route["ids"]},
                                    planner=planner, **args)
        horizon.verify_plan(plan, grants, carry=carry)
        work = run(plan.graph, plan.event_prices, identity="sim-real-v8-slice",
                   bindings=binds, witness=plan.witness, resource_attribution=True)
        out[name] = {"ticks": work["makespan_ticks"], "sd_bytes": plan.traffic.sd_bytes,
                     "pi_bytes": plan.traffic.pi_bytes, "next": [r.band.id for r in plan.next_carry],
                     "candidates": plan.candidates_tried, "cart": [
                         (r.band.id, hex(r.address)) for r in plan.reservations if r.space == "cart"]}
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--v8", type=Path)
    args, rest = cli.parse_known_args()
    if args.v8:
        print(json.dumps(compare_v8(args.v8), indent=2))
    else:
        unittest.main(argv=[__file__, *rest])

# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
