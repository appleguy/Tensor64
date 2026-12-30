"""Exercise the shared carried cut with two real one-fragment N1 experts."""
from dataclasses import replace
from unittest import TestCase, main

from codesign.planner import n1_retained as live, shape
from codesign.planner.n1_host_graph import marker, read_workload
from codesign.tick_e2e import joint_guest as guest, joint_residency as jr, model_description as md, whole_token, token_cpsat


def retained_experts():
    catalog = shape.Shape()
    image = catalog.manifest["export_sha256"]
    layer = shape.LAYERS[0]
    experts = []
    for obj in catalog.obj.values():
        if obj.kind != "expert" or not obj.name.startswith(f"{layer}.x"):
            continue
        cuts = tuple(shape.transfers(obj))
        if len(cuts) == 1:
            (source, length), = cuts
            experts.append(jr.CatalogSpan(obj.name, image, "expert", length, source))
            if len(experts) == 2:
                return tuple(experts)
    raise ValueError("two one-fragment experts required in the first N1 layer")


def retained_sequence():
    a, b = experts = retained_experts()
    if a.pi_bytes != b.pi_bytes:
        raise ValueError("different N1 expert sizes")
    ram_base, guard = 0x10000, 16
    grants = {
        "cart": jr.Grant(tuple(sorted((x.source, x.source + x.pi_bytes) for x in experts)),
                         align=2, guard_before=0, guard_after=0),
        "rdram": jr.Grant(((ram_base - guard, ram_base + a.pi_bytes + guard),),
                          guard_before=guard, guard_after=guard),
    }
    current = tuple(jr.Resident("cart", x, x.source, f"image/{x.id}", f"image/{x.id}.ready")
                    for x in experts)
    streams = []
    for name, admitted in (("seed", a), ("hit", a), ("replace", b)):
        read = read_workload(name, "expert", extent={"source": admitted.source,
                                                      "bytes": admitted.pi_bytes})
        request = jr.Request("load", admitted, "known", ("use",), None, marker(1), marker(1))
        policy = jr.Policy(mode="fixed", keep=tuple(("cart", x.id) for x in experts) +
                           (("rdram", admitted.id),))
        plan = jr.plan_decision(read.graph, read.event_prices, (request,), grants,
                                entry=md.GRAPH_ENTRY, boundary=md.GRAPH_BOUNDARY, decision=name,
                                known=("known",), carry=current, policy=policy)
        jr.verify_plan(plan, grants, carry=current)
        streams.append((name, plan, streams[-1][0] if streams else None))
        current = plan.next_carry
    return tuple(streams), ram_base


class RetainedCuts(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.streams, cls.ram_base = retained_sequence()

    def test_fill_hit_and_replace_one_guarded_n1_slot(self):
        joined = whole_token.join(self.streams, carry=True,
                                  after={"seed": (("publish.slot", None),)})
        plans = [plan for _, plan, _ in self.streams]
        transfers = [plan.transfers[0] for plan in plans]
        self.assertEqual([x.mode for x in transfers], ["cart_hit", "ram_hit", "cart_hit"])
        self.assertEqual([p.traffic.pi_bytes for p in plans],
                         [transfers[0].band.pi_bytes, 0, transfers[2].band.pi_bytes])
        self.assertEqual(sum(p.traffic.sd_calls for p in plans), 0)
        slots = [next(r for r in p.next_carry if r.space == "rdram") for p in plans]
        self.assertEqual([r.address for r in slots], [self.ram_base] * 3)
        self.assertEqual(len({r.guarded_range for r in slots}), 1)
        self.assertEqual(slots[0].band, slots[1].band)
        self.assertNotEqual(slots[1].band, slots[2].band)
        originals = tuple(r.band for r in plans[0].next_carry if r.space == "cart")
        for plan in plans:
            self.assertEqual(tuple(r.band for r in plan.next_carry if r.space == "cart"),
                             originals)
        events = {e.id: e for e in joined.model.graph.events}
        reservations = {r.id: r for r in joined.reservations}
        first = reservations["0/" + transfers[0].ram]
        hit = reservations["1/" + transfers[1].ram]
        replacement = reservations["2/" + transfers[2].ram]
        self.assertEqual(first.release, joined.cuts["seed"].done)
        self.assertIn(first.release, events[hit.acquire].prerequisites)
        old, = (r for r in joined.reservations if r.id.startswith("2/")
                and r.space == "rdram" and r.incoming)
        self.assertIn(hit.release, events[old.acquire].prerequisites)
        self.assertIn(old.release, events[replacement.acquire].prerequisites)
        clock = joined.witness
        self.assertLessEqual(clock["0/" + slots[0].ready_event].end, clock["1/use"].start)
        self.assertLessEqual(clock["1/use"].end, clock["2/" + transfers[2].events["pi_issue"]].start)
        self.assertEqual(joined.verify(clock), clock[joined.cuts["replace"].done].end)
        solution = token_cpsat.solve(joined, seconds=1)
        self.assertEqual(joined.verify(solution.witness), solution.ticks)
        self.assertLessEqual(solution.witness[old.release].end,
                             solution.witness[replacement.acquire].start)

    def test_carry_cannot_silently_disappear(self):
        name, hit, owner = self.streams[1]
        bad = replace(hit, reservations=tuple(
            r for r in hit.reservations if not r.incoming or r.space != 'rdram'))
        with self.assertRaisesRegex(ValueError, "preceding carry"):
            whole_token.join((self.streams[0], (name, bad, owner)), carry=True)

    def test_immediate_owner_and_ready_must_match(self):
        name, hit, owner = self.streams[1]
        old, = (r for r in hit.reservations if r.space == "rdram" and r.incoming)
        for field, value in (("prior_lease", "stale.lease"), ("prior_ready", "stale.ready"),
                             ("address", old.address + 16), ("range", (0, 16))):
            with self.subTest(field=field):
                bad = replace(hit, reservations=tuple(
                    replace(r, **{field: value}) if r.id == old.id else r for r in hit.reservations))
                with self.assertRaises(ValueError):
                    whole_token.join((self.streams[0], (name, bad, owner), self.streams[2]), carry=True)

    def test_no_open_cut_while_retention_is_carried(self):
        with self.assertRaises(ValueError):
            whole_token.join(self.streams, carry=True, advance=("hit",))


class RetainedGuest(TestCase):
    def test_exact_assembly_hit_and_retirement(self):
        # An asymmetric split catches swapping either offsets or lengths.
        page, size, base = live.PI_PAGE, 48, 0x11000
        for source, lengths in ((page, (48,)), (page-14, (14, 34))):
            with self.subTest(source=source):
                wave, fill, fill_rows, hit, hit_rows, retire = live.retained_read(
                    "tiny.image", source, size, base)
                cart_hits = tuple(t.mode for t in fill.transfers)
                ram_hits = tuple(t.mode for t in hit.transfers)
                count = len(lengths)
                self.assertEqual(cart_hits, ("cart_hit",) * count)
                self.assertEqual(ram_hits, ("ram_hit",) * count)
                self.assertEqual(tuple(t.band.pi_bytes for t in hit.transfers), lengths)
                self.assertEqual(fill.traffic.pi_bytes, size)
                self.assertEqual(hit.traffic.pi_bytes, 0)
                self.assertEqual([op for _, op, _, _ in fill_rows if op == "PI_ISSUE"],
                                 ["PI_ISSUE"] * count)
                self.assertEqual(hit_rows, [(i, op, i, i)
                                            for op in ("USE", "RELEASE") for i in range(count)])
                hit_wave = replace(wave, model=replace(wave.model, identity=hit.decision),
                                   carry=fill.next_carry)
                self.assertEqual(guest.emit(hit_wave, hit), hit_rows)
                with self.assertRaises(ValueError):
                    guest.joint_assembly.verify(hit_wave, hit, hit_rows[::-1])
                changed = replace(wave.requests[0], pi=marker(2))
                with self.assertRaises(ValueError):
                    guest.emit(replace(wave, requests=(changed, *wave.requests[1:])), fill)
                ram = [r for r in hit.reservations if r.space == "rdram"]
                self.assertEqual([r.address for r in ram],
                                 [base] if count == 1 else [base, base+14])
                events = {event.id: event for event in retire.graph.events}
                commit = events[retire.decision+".commit"]
                self.assertEqual(len(retire.evictions), count)
                for r in retire.reservations:
                    if r.space == "rdram":
                        self.assertIn(r.release, commit.prerequisites)
                whole_token.join((("fill", fill, None), ("hit", hit, "fill")), carry=True)
                for field, value in (("lease", "stale"), ("ready_event", "stale"),
                                     ("address", base+2)):
                    with self.subTest(field=field):
                        stale = (*fill.next_carry[:-1], replace(fill.next_carry[-1], **{field: value}))
                        with self.assertRaises(ValueError):
                            guest.emit(replace(hit_wave, carry=stale), hit)
                if count > 1:
                    with self.assertRaises(ValueError):
                        guest.retained_assembly(replace(hit_wave, carry=fill.next_carry[:-1]))


if __name__ == "__main__":
    main()


# indexed_n1 and tensor64-lead · GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
