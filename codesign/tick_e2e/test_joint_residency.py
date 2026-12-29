"""Small host checks through canonical Tick solve, verification and workload."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import unittest

from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.verify_schedule import Interval
from codesign.tick_e2e.workload import run

try:
    from codesign.tick_e2e import joint_residency as jr
except ImportError:
    import joint_residency as jr


def ticks(value):
    return Quantity(value, "cp0_tick", "synthetic", "two route waves")


def band(expert):
    return jr.Band(f"v8.l0.e{expert}.gate.r0", "synthetic-fixture-image", 0, expert,
                   "gate", 0, expert * 512, 2000 + expert, 1, 432, 421, 16)


A, B, C = (band(i) for i in range(3))
CART = jr.Grant(((0x1000, 0x1220), (0x3000, 0x3220)), align=16)
RAM = jr.Grant(((0x80401000, 0x804011E0),), align=16)
GRANTS = {"cart": CART, "rdram": RAM}
BUDGET = jr.Budget(seconds_per_candidate=0.75)


def decision(tag, bands, policy, carry=(), grants=GRANTS, **options):
    begin, route, end = (tag + suffix for suffix in (".begin", ".route", ".end"))
    def event(id, operation, deps=(), cpu=False):
        return Event(id, operation, deps, ("cpu",) if cpu else (), "fixture",
                     service_ref=operation if cpu else None)
    events = [event(begin, "entry"), event(route, "route", (begin,), cpu=True)]
    previous = route
    requests, prices = [], {route: ticks(3)}
    for n, b in enumerate(bands):
        req = f"{tag}.req{n}"
        projects = (req + ".p0", req + ".p2")
        for p in projects:
            events.append(event(p, "project", (previous,), cpu=True))
            prices[p] = ticks(5)
            previous = p
        requests.append(jr.Request(req, b, route, projects, ticks(80), ticks(12), ticks(1)))
    events.append(event(end, "boundary", (previous,)))
    return jr.plan_decision(Graph(tuple(events), complete=True), prices, requests, grants,
                            entry=begin, boundary=end, decision=tag,
                            known=options.pop("known", (route,)), carry=carry,
                            policy=policy, budget=BUDGET, **options)


def two_decisions():
    fixed = jr.Policy(mode="fixed", keep=(("cart", A.id),))
    online = jr.Policy(observed=((A.id, 1), (B.id, 3)), max_resident_units=1)
    first_fixed = decision("prefill", (A, B), fixed)
    first_online = decision("prefill", (A, B), online)
    second_fixed = decision("decode", (B, C), fixed, first_fixed.next_carry)
    second_online = decision("decode", (B, C), online, first_online.next_carry)
    hindsight = jr.Policy(mode="hindsight", keep=(("cart", B.id),))
    first_hindsight = decision("prefill", (A, B), hindsight)
    second_hindsight = decision("decode", (B, C), hindsight, first_hindsight.next_carry)
    return {"fixed": (first_fixed, second_fixed), "online": (first_online, second_online),
            "hindsight": (first_hindsight, second_hindsight)}


def eviction_case():
    only = {"cart": replace(CART, windows=CART.windows[:1]), "rdram": RAM}
    keep_a = jr.Policy(mode="fixed", keep=(("cart", A.id),))
    first = decision("seed", (A,), keep_a, grants=only)
    keep_b = replace(keep_a, keep=(("cart", B.id),))
    second = decision("next", (A, B), keep_b, first.next_carry, only)
    return only, first, second


class JointResidencyTests(unittest.TestCase):
    def test_aligned_addresses_match_independent_permission_check(self):
        grant = jr.Grant(((3, 100), (100, 144), (180, 253)),
                         ((201, 206), (1, 8), (47, 51), (132, 189)),
                         align=7, guard_before=3, guard_after=2)
        for size in (1, 10, 24, 39, 90):
            self.assertEqual(list(grant.addresses(size)),
                             [x for x in range(254) if grant.permits(x, size)])
        with self.assertRaises(ValueError):
            list(grant.addresses(0))

    @classmethod
    def setUpClass(cls):
        cls.arms = two_decisions()

    def test_two_decisions_and_workload_witness(self):
        fixed, online = self.arms["fixed"], self.arms["online"]
        self.assertEqual([x.traffic.sd_bytes for x in fixed], [1024, 1024])
        self.assertEqual([x.traffic.sd_bytes for x in online], [1024, 512])
        self.assertEqual([x.traffic.pi_bytes for x in fixed], [864, 864])
        self.assertEqual([x.traffic.pi_bytes for x in online], [864, 864])
        for arm in self.arms.values():
            carry = ()
            for plan in arm:
                self.assertEqual(jr.verify_plan(plan, GRANTS, carry=carry), plan.result.makespan)
                work = run(plan.graph, plan.event_prices, identity={"fixture": plan.decision},
                           bindings=plan.bindings, witness=plan.witness, resource_attribution=True)
                self.assertEqual(work["timing_source"], "verified_solver_witness")
                self.assertEqual(work["makespan_ticks"], plan.result.makespan)
                self.assertIn("resource_attribution", work)
                self.assertEqual(work["attribution"]["pi.transfer"]["bytes"], 864)
                carry = plan.next_carry
        old = online[0].next_carry[0]
        new = next(r for r in online[1].reservations if r.incoming)
        self.assertEqual((old.address, old.lease, old.ready_event),
                         (new.address, new.prior_lease, new.prior_ready))
        self.assertEqual(online[1].transfers[0].mode, "cart_hit")

    def test_eviction_and_reuse_after_join(self):
        only, first, second = eviction_case()
        old, new = (r for r in second.reservations if r.space == "cart")
        self.assertEqual(old.address, new.address)
        self.assertEqual(second.evictions, (old.id,))
        acquire = next(e for e in second.graph.events if e.id == new.acquire)
        self.assertIn(old.release, acquire.prerequisites)
        old_join = second.transfers[0].events["pi_join"]
        self.assertLessEqual(second.witness[old_join].end, second.witness[old.release].start)
        self.assertLess(second.witness[old.release].end, second.witness[new.acquire].start)

        # Even a witness obeying precedence cannot reuse address at the closed
        # Tick release endpoint. Use an otherwise idle tick before its SD start.
        bad = dict(second.witness)
        prior = bad[old.release].end
        duration = bad[new.acquire].end - bad[new.acquire].start
        bad[new.acquire] = Interval(prior, prior + duration)
        with self.assertRaisesRegex(ValueError, "timed live address alias"):
            jr.verify_plan(replace(second, result=replace(second.result, witness=bad)),
                           only, carry=first.next_carry)

    def test_grants_and_incoming_alias(self):
        overlapping = (jr.Resident("cart", A, 0x1010), jr.Resident("cart", B, 0x1010))
        with self.assertRaisesRegex(ValueError, "incoming reservations overlap"):
            decision("overlap", (C,), jr.Policy(), overlapping)
        denied = {"cart": replace(CART, exclusions=CART.windows), "rdram": RAM}
        with self.assertRaises(jr.NoFeasiblePlan):
            decision("denied", (A,), jr.Policy(), grants=denied)
        old = self.arms["online"][0]
        r = old.reservations[0]
        tampered = replace(r, guard_after=r.guard_after + 1)
        with self.assertRaisesRegex(ValueError, "invalid physical reservation"):
            jr.verify_plan(replace(old, reservations=(tampered, *old.reservations[1:])), GRANTS)

    def test_verifier_checks_carry_before_and_after_the_wave(self):
        first, second = self.arms["online"]
        carried = first.next_carry
        changed = replace(carried[0], guarded_range=(0, 1))
        with self.assertRaisesRegex(ValueError, "guarded range"):
            jr.verify_plan(second, GRANTS, carry=(changed, *carried[1:]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            jr.verify_plan(second, GRANTS, carry=(*carried, carried[0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            jr.verify_plan(replace(first, next_carry=(*carried, carried[0])), GRANTS)

    def test_observation_and_atomic_group(self):
        with self.assertRaisesRegex(ValueError, "unobserved"):
            decision("unseen", (A,), jr.Policy(), known=())
        group = ((A.id, B.id),)
        with self.assertRaisesRegex(ValueError, "every band"):
            decision("partial", (A,), jr.Policy(mode="fixed", keep=(("cart", A.id),),
                                                groups=group))

    def test_group_carry_is_atomic_and_uses_joint_ready_fence(self):
        policy = jr.Policy(mode="fixed", keep=(("cart", A.id), ("cart", B.id)),
                           groups=((A.id, B.id),))
        first = decision("group_seed", (A, B), policy)
        group, = first.groups
        self.assertEqual({r.ready_event for r in first.next_carry}, {group.ready})
        self.assertTrue(all(first.witness[r.ready].end <= first.witness[group.ready].start
                            for r in first.reservations if r.id in group.reservations))
        second = decision("group_hit", (B,), policy, first.next_carry)
        self.assertEqual(second.transfers[0].mode, "cart_hit")
        self.assertEqual(second.traffic.sd_calls, 0)
        with self.assertRaisesRegex(ValueError, "complete ready receipt"):
            decision("missing_band", (B,), policy, first.next_carry[:1])

    def test_ram_hit_and_same_prompt_traffic(self):
        p = jr.Policy(mode="fixed", keep=(("rdram", A.id),))
        first = decision("ram_seed", (A,), p)
        second = decision("ram_again", (A,), p, first.next_carry)
        self.assertEqual(second.transfers[0].mode, "ram_hit")
        self.assertEqual((second.traffic.sd_bytes, second.traffic.pi_bytes), (0, 0))

    def test_cart_bus_contention(self):
        serialized = decision("serial", (A, B), jr.Policy(mode="fixed"))
        parallel = decision("parallel", (A, B), jr.Policy(mode="fixed"), shared_bus=False)
        self.assertLess(parallel.result.makespan, serialized.result.makespan)
        self.assertEqual(parallel.traffic, serialized.traffic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit", type=Path)
    parser.add_argument("--tbrf-control", type=Path)
    parser.add_argument("--eviction", action="store_true")
    args, unittest_args = parser.parse_known_args()
    if args.tbrf_control:
        control = jr.tbrf_control(
            json.loads((args.tbrf_control / "TBRF-CONTROL-PLACEMENT.json").read_text()),
            json.loads((args.tbrf_control / "score.json").read_text()))
        assert [step["expert_hits"] for step in control["steps"]] == [6, 3, 17]
        total = control["decode_total"]
        assert (total["sd_calls"], total["sd_bytes"], total["pi_bytes"]) == (
            3454, 89309184, 205735424)
        assert (total["hit_bands"], total["hit_bytes"]) == (728, 19509248)
        output = json.dumps(control, indent=2) + "\n"
        if args.emit:
            args.emit.write_text(output)
        else:
            print(output, end="")
    elif args.emit:
        if args.eviction:
            grants, first, second = eviction_case()
            arms = {"evict_reuse": (first, second)}
        else:
            grants, arms = GRANTS, two_decisions()
        document = {"schema": "t64.tick.joint-residency-fixture.v1", "evidence": "synthetic",
                    "grants": {k: asdict(g) for k, g in grants.items()},
                    "arms": {k: [p.to_dict() for p in v] for k, v in arms.items()}}
        args.emit.write_text(json.dumps(document, indent=2) + "\n")
    else:
        unittest.main(argv=[__file__, *unittest_args])


# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
