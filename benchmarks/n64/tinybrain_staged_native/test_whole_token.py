"""No file inputs. Exercise the common selector output on small fixed plans."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from codesign.tick_e2e import joint_residency as jr, whole_token
from codesign.tick_e2e.test_joint_residency import decision, A, B, ticks


class TestWholeToken(TestCase):
    @classmethod
    def setUpClass(cls):
        fixed = jr.Policy(mode="fixed")
        cls.cold = decision("route", (A,), fixed)
        keep = jr.Policy(mode="hindsight", keep=(("cart", A.id),))
        init = decision("pin", (A,), keep)
        cls.hit = decision("hit", (A,), keep, init.next_carry)

    def test_fixed_projection(self):
        a = self.cold
        b = decision("other", (B,), jr.Policy(mode="fixed"))
        x = whole_token.join([("a", a, None), ("b", b, "a")],
                             after={"a": [("unpriced", None), ("router", ticks(7))]})
        self.assertEqual(x.verify(x.witness), a.result.makespan + b.result.makespan + 7)
        self.assertEqual(x.cuts["b"].admission, x.cuts["a"].done)
        self.assertEqual(len(x.markers), 1)
        self.assertEqual(len(x.streams), 2)
        self.assertEqual(len(x.reservations), 4)
        shifted = dict(x.witness)
        shifted[x.cuts["b"].first_use] = shifted[x.cuts["a"].first_use]
        with self.assertRaises(ValueError):
            x.verify(shifted)
        with self.assertRaises(ValueError):
            whole_token.join([("b", b, "a")])
        with self.assertRaises(ValueError):
            whole_token.join([("a", a, None), ("b", b, None)], advance=("b",))

    def test_open_preserves_ticket_and_alias_order(self):
        h = self.hit
        x = whole_token.join([("a", h, None), ("b", h, None)], advance=("b",))
        events = {e.id: e for e in x.model.graph.events}
        self.assertFalse(x.cuts["b"].closed)
        self.assertIn("0/" + h.transfers[-1].events["ram_ready"], events["1/hit.begin"].prerequisites)
        r, = (r for r in h.reservations if r.space == "rdram")
        self.assertIn("0/" + r.release, events["1/" + r.acquire].prerequisites)
        self.assertIn(x.cuts["a"].done, events["1/" + h.transfers[0].events["pi_join"]].prerequisites)
        self.assertIn(x.cuts["a"].done, events[x.cuts["b"].first_use].prerequisites)

    def test_retained_catalog_not_rebound(self):
        with self.assertRaisesRegex(ValueError, "catalog"):
            whole_token.join([("a", self.hit, None), ("b", self.cold, None)])

    def test_computed_slices_end_at_the_reader(self):
        p = self.hit
        first, last = p.transfers[0].consumers
        def bind(reader, key="fixed_result"):
            return replace(p, bindings={first: {key: (128, 140, reader)},
                                        last: {key: (140, 144, reader)}})
        token = whole_token.join([("head", bind(last), None),
                                  ("tail", bind("scan"), None)],
                                 after={"tail": [("scan", None), ("publish", None)]})
        events = {e.id:e for e in token.model.graph.events}
        scan, publish = token.markers
        self.assertEqual(len(events["0/"+last].reads), 2 + len(
            next(e for e in p.graph.events if e.id == last).reads))
        self.assertIn("0/"+last, events["1/"+first].prerequisites)
        self.assertEqual(len(events[scan].reads), 2)
        self.assertIn(scan, events[publish].prerequisites)
        self.assertEqual(token.verify(token.witness), 2*p.result.makespan)
        with self.assertRaisesRegex(ValueError, "fixed result"):
            whole_token.join([("missing", bind("scan"), None)])
        with self.assertRaisesRegex(ValueError, "fixed copy"):
            whole_token.join([("wrong", bind("scan", "fixed_output"), None)],
                             after={"wrong": [("scan", None)]})

    def test_prepared_input_and_local_drains_survive_replanning(self):
        from token_search_v6 import _retain_results
        first, last = self.hit.transfers[0].consumers
        source = replace(self.hit, bindings={first: dict(fixed_result=(128, 140, 'scan'))})
        p = _retain_results(source, self.hit)
        p = replace(p, graph=replace(p.graph, events=tuple(
            replace(e, resources=('rsp',)) if e.id in (first, last) else e
            for e in p.graph.events)))
        self.assertEqual(p.bindings[first]["fixed_result"], (128, 140, 'scan'))
        with self.assertRaisesRegex(ValueError, "lost"):
            _retain_results(source, replace(self.hit, transfers=()))
        service = whole_token.Service(ticks(5), ('cpu', 'rsp', 'sp_dma'))
        dma = {f'{i}/{use}':dict(fixed_input=('shared', 256, 272))
               for i in range(2) for use in (first, last)}
        args = [('q', p, None), ('k', p, None)]
        after = {name:[('scan', service)] for name, *_ in args}
        token = whole_token.join(args, after=after, sp_dma=dma)
        self.assertEqual(token.verify(token.witness), 2*(p.result.makespan + 5))
        events = {e.id:e for e in token.model.graph.events}
        self.assertEqual(events['token.0.after.0'].resources, service.resources)
        self.assertNotEqual(events['token.0.after.0'].reads, events['token.1.after.0'].reads)
        input_region, = (x for x in token.reservations if x.id.endswith('.input@0'))
        self.assertEqual((input_region.acquire, input_region.release), ('0/'+first, '1/'+last))
        for key in dma:
            self.assertIn(input_region.id, events[key].reads)
        dma['1/'+last]['fixed_input'] = ('shared', 256, 288)
        with self.assertRaisesRegex(ValueError, 'inconsistent prepared'):
            whole_token.join(args, after=after, sp_dma=dma)

    def test_activation_planes_and_tail_price(self):
        from whole_token_v6 import _activation, _price_tail
        nm = dict(projection_input=(0x1000, 0x1d20))
        def activation(role, width):
            return _activation(nm, SimpleNamespace(layer=2, role=role), 'q8', width,
                               dict(Q8_ACTIVATION_ADDR=2048, Q8_ACTIVATION_BYTES=512,
                                    INPUT_VECTOR_BYTES=0x690),
                               dict(activation=(2048, 2560)))
        meta, lease = activation('q', 768)
        self.assertEqual(lease, activation('k', 768)[1])
        self.assertNotEqual(lease, activation('v', 768)[1])
        self.assertEqual(meta['dma'], ((4096,2048,512), (4608,2048,512), (5120,2048,512)))
        self.assertEqual(meta['writeback'], ((4096, 5632),))
        self.assertEqual(lease[1:], (4096, 4096 + 0x690))
        self.assertEqual(meta['dma_bytes'], 1536)
        nm["projection_input"] = (0x1000, 0x1600)
        with self.assertRaisesRegex(ValueError, 'activation'):
            activation('q', 768)
        nm["projection_input"] = (0x1000, 0x1d20)
        for width in (0, 767, 1024):
            with self.assertRaisesRegex(ValueError, 'activation'):
                activation('v', width)
        from codesign.tick_e2e.joint_guest import Wave
        from codesign.tick_e2e.workload import ModelWorkload
        wave = Wave(ModelWorkload(self.hit.graph, {'last':ticks(200)}, 'head', {}),
                    (SimpleNamespace(consumers=('last',)),), {}, (), jr.Policy(), frozenset(), {})
        slices = dict(prior=(0, 12, 'prior'), last=(0, 4, 'scan'))
        calibration = dict(ticks=[100, 108], scores_per_decision=4, source='test')
        priced, tail = _price_tail(wave, slices, 'scan', calibration)
        self.assertEqual(tail.cost.value, 26)
        self.assertEqual(priced.model.event_prices['last'].value + tail.cost.value, 200)
        self.assertEqual(wave.model.event_prices['last'].value, 200)

    def test_emulated_costs_refuse_changed_plan_or_symbols(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        import whole_token_v6 as v6
        spec = {"measurements": "measurements.json"}
        table = [{"context": {"symbols": "old"}, "programs": [{"rom": "r", "plan": "p"}]}]
        args = (Path("spec.json"), spec, Path("bundle.json"),
                dict(inputs={}, observe=True, reference_rom="r"),
                dict(linked="link.nm"), dict(position=23), dict(selected={}))
        with patch.object(Path, "read_text", return_value=json.dumps(table)), \
                patch("plan_measurements.context", return_value=table[0]["context"]) as context, \
                patch("plan_measurements.exported_plan", return_value="p") as export:
            self.assertEqual(v6._measured_cpu_rom(*args), "r")
            export.return_value = "different"
            with self.assertRaises(ValueError):
                v6._measured_cpu_rom(*args)
            export.return_value = "p"
            context.return_value = {"symbols": "relocated"}
            with self.assertRaises(ValueError):
                v6._measured_cpu_rom(*args)

    def test_captured_preparation_blocks_pi_and_retires_once(self):
        from whole_token_v6 import _bind_retirements
        band = replace(B, role="q", layer=0)
        q = decision("matrix", (band,), jr.Policy(mode="fixed"))
        base = whole_token.join([("a", self.cold, None), ("q", q, None)],
                                after={"a": [], "q": [("drain.q0", None)]})
        common = dict(pi_overlap_master=0, sp_dma_overlap_master=0, parent_overlap_master={},
                      pi_issues=0, pi_joins=0, rsp_starts=0)
        prep = dict(common, ticks=3, master=[12,24], first_pi_master=25)
        drain = dict(common, ticks=2, master=[28,36], cut_id="token.1.after.0", matched_pi_calls=1)
        def replay(a=prep, b=drain):
            return _bind_retirements(base, dict(phase_master=[0,40], parent_events={}, rom_zhash="r",
                                     events={"drain.q0": b, "prepare.q0": a}))
        bound = replay()
        self.assertEqual(bound.verify(bound.witness), base.verify(base.witness) + 5)
        self.assertEqual(bound.cuts["q"].previous, "token.0.after.0")
        self.assertFalse(bound.markers)
        for a, b in [(dict(prep, first_pi_master=23), drain), (prep, dict(drain, cut_id="wrong")),
                     (dict(prep, sp_dma_overlap_master=1), drain), (prep, dict(drain, master=[20,28]))]:
            with self.assertRaises(ValueError):
                replay(a, b)

    def test_rolling_expert_services_straddle_activation_before_mix(self):
        from whole_token_v6 import _expert_services
        ns = SimpleNamespace
        def packet(role):
            return ns(cart="c", band=ns(layer=0, expert=3, role=role, pi_bytes=512, pi_offset=0),
                      events=dict(ram_release="released", sd_ready="ready"))
        router = ns(transfers=(packet("router"),))
        stream = ns(transfers=(packet("gate"), packet("up"), packet("down")),
                    reservations=(ns(id="c", address=4096),))
        token = ns(streams=(("router",router,None), ("rolling",stream,None)))
        common = dict(rom_zhash="r", elf_zhash="e", image="m", position=1, layers=1,
                      evidence="ares_emulated_cpu", phase_master=[0,100])
        calls = {}
        anchors = dict(first_pi_cart=4096, first_pi_bytes=512, router_last_pi_join_master=4,
                       gate_release_return_master=24, activation_window_master=[32,44],
                       down_final_sp_dma_end_master=72, next_pi_master=92)
        for op, cut, start, count in (
                ("prepare.gate0","shared_gate_prepare",8,2),
                ("drain.L0.E3","gate_up_drain",28,2),
                ("prepare.down.L0.E3","q4_down_prepare",44,1),
                ("drain.down.L0.E3","q4_down_drain",76,1)):
            calls[op] = dict(operation=op, cut=cut, master=[start,start+4], ticks=1,
                             wave_index=1, wave="rolling", layer=0, wave_expert=3,
                             expert=None if cut=="shared_gate_prepare" else 3,
                             anchors=dict(anchors, pi_calls=count, first_pi_master=16 if count==2 else 56),
                             parent_overlap_master={}, pi_overlap_master=0, sp_dma_overlap_master=0,
                             rsp_starts=0)
        data = dict(common, schema="tick-expert-cpu-v1", parent_schema="tick-retirement-cpu-v1",
                    events=calls)
        def bind(**changes):
            after = dict(router=[("consume",ticks(2))],
                         rolling=[("mix0",ticks(1)),("L0.E3.activate",ticks(3))])
            parent = dict(common, schema=data["parent_schema"], parent_events={}, events={},
                          expert_cpu=dict(data, **changes))
            _expert_services(token, after, parent, [{"group":"Q4"}])
            return after
        after = bind()
        self.assertEqual(after["router"][-1][0], "prepare.gate0")
        self.assertEqual(after["rolling"][0][0], "drain.down.L0.E3")
        cuts = dict(after["rolling"])
        self.assertEqual(cuts["drain.L0.E3"].successor, "L0.E3.activate")
        self.assertEqual(cuts["prepare.down.L0.E3"].predecessor, "L0.E3.activate")
        with self.assertRaises(ValueError):
            bind(rom_zhash="other")
        calls["prepare.down.L0.E3"]["master"]=[28,32]
        with self.assertRaises(ValueError):
            bind()

    def test_cpu_services_respect_chronology_and_cost_domain(self):
        from whole_token_v6 import _cpu_cut_prices
        attend = dict(ticks=2, master=[7, 12], pi_overlap_master=0)
        residual = dict(ticks=3, master=[16, 28], pi_overlap_master=0)
        def bind(a=attend, r=residual):
            services = dict(schema="tick-attention-cpu-v1", evidence="ares_emulated_cpu",
                            rom_zhash="rom", image="weights", position=7, layers=1,
                            phase_master=[4, 30], events=dict(residual0=r, attend0=a))
            return _cpu_cut_prices(services, "rom", "weights", 7, 1)
        self.assertEqual([v.value for v in bind().values()], [2, 3])
        for kw in (dict(master=[11, 20]), dict(master=[20, 32]),
                   dict(pi_overlap_master=1), dict(ticks=4)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                bind(r=dict(residual, **kw))

    def test_cut_partition(self):
        from whole_token_v6 import _cut_prices
        t = SimpleNamespace(doc=dict(layers=12, top_k=4, image="model"),
                            route=[dict(position=23, ids=[7, 5, 2, 1]) for _ in range(12)],
                            fixed=[{2} if i < 6 else set() for i in range(12)])
        cal = dict(position=23, image="model", layers=12, batches=48,
                   activation=3691378, combine=527648, source="fixture")
        p = _cut_prices(t, cal)
        self.assertEqual(len(p), 60)
        self.assertEqual(sum(p[f"mix{i}"].value for i in range(12)), 527648)
        self.assertEqual(sum(p[f"L{i}.E2.activate"].value for i in range(6)), 461422)
        self.assertEqual(sum(q.value for q in p.values()), 527648 + 3691378)
        self.assertFalse(_cut_prices(t, None))
        self.assertFalse(_cut_prices(t, cal, {"prompt":"unmatched"}))
        self.assertFalse(_cut_prices(t, dict(cal, position=25)))
        self.assertFalse(_cut_prices(t, dict(cal, image="other")))
        t.route[1]["ids"][1] = 7
        with self.assertRaises(ValueError):
            _cut_prices(t, cal)

    def test_matched_activation_changes_prices_before_replay(self):
        from whole_token_v6 import _cut_prices
        t = SimpleNamespace(doc=dict(layers=2, top_k=2, image="image"),
                            route={0: dict(position=23, ids=[1, 3]),
                                   1: dict(position=23, ids=[2, 4])},
                            fixed=[{1}, set()])
        workload = {"position": 23, "prompt": "b18"}
        cal = dict(workload=workload, position=23, image="image", layers=2, batches=4,
                   activation=100, combine=20, source="pair", reference_rom="ref")
        pair = dict(schema="tick-activation-cpu-v1", evidence="physical_matched_activation",
                    workload=workload, image="image", position=23, calibration_source="pair",
                    reference_rom="ref", candidate_rom="new", cut="OP6.outside_reader",
                    routes=[[1, 3], [2, 4]], reference_ticks=100, candidate_ticks=88)

        def price(rom, service=pair):
            return _cut_prices(t, cal, workload, activation_service=service, rom=rom)

        ref, new = price("ref"), price("new")
        self.assertEqual(ref, _cut_prices(t, cal, workload))
        self.assertEqual(sum(q.value for q in new.values()), 108)
        self.assertEqual(new["mix0"], ref["mix0"])
        self.assertEqual(new["L0.E1.activate"].evidence_class, "aggregate_proration")
        exact = dict(pair, events={"L0.E1.activate": {"reference": 28, "candidate": 16}})
        ref, new = price("ref", exact), price("new", exact)
        self.assertEqual(sum(q.value for q in ref.values()), 120)
        self.assertEqual(sum(q.value for q in new.values()), 108)
        self.assertEqual(new["L0.E1.activate"].evidence_class, "physical_matched_activation")
        self.assertEqual(new["L1.E2.activate"], ref["L1.E2.activate"])
        self.assertEqual(sum(q.value for q in price("new", dict(exact, candidate_ticks=87)).values()),
                         107)
        for bad in (dict(pair, routes=[[3, 1], [2, 4]]),
                    dict(pair, reference_ticks=101),
                    dict(pair, events={"mix0": {"reference": 28, "candidate": 16}}),
                    dict(exact, candidate_ticks=15)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                price("new", bad)
        with self.assertRaises(ValueError):
            price("different ROM")

    def test_in_place_transform(self):
        from codesign.tick_e2e.event_ir import Event, Graph
        from codesign.tick_e2e.verify_schedule import Interval
        from whole_token_v6 import _rolling_cut
        ns = SimpleNamespace
        def tx(role, **events):
            return ns(band=ns(layer=0, expert=4, role=role), id=role, consumers=(role,),
                      mode="fill", events=events)
        gu = (tx("gate", ram_ready="gate"), tx("up", ram_release="release"))
        down = tx("down", sd_ready="ready", ram_ready="ready")
        events, stamps, costs = [], {}, {}
        def add(key, resource, deps, start, end):
            events.append(Event(key, key, deps, (resource,) if end > start else (), "fixture", key if end > start else None))
            stamps[key] = Interval(start, end)
            if end > start:
                costs[key] = ticks(end-start)
        add("gate", "rsp", (), 0, 3)
        add("up", "rsp", ("gate",), 3, 5)
        add("release", "cpu", ("up",), 5, 5)
        add("read", "sd", (), 0, 9)
        add("ready", "cpu", ("release", "read"), 9, 10)
        add("down", "rsp", ("ready",), 10, 13)
        p = ns(graph=Graph(tuple(events), complete=True), transfers=(*gu, down),
               bindings={"gate": dict(fixed_result=(128, 144, "transform")),
                         "up": dict(fixed_result=(144, 160, "transform", "packed"))},
               traffic=ns(sd_calls=1), reservations=(), event_prices=costs,
               witness=stamps, result=ns(makespan=13))
        def join(cost, prepare=None):
            cut = _rolling_cut(p, "transform", cost)
            after = [cut, ("other", None)]
            if prepare:
                after.append(("prep", whole_token.Interior("transform", "ready", ticks(2))))
            return whole_token.join([("wave", p, None)], after={"wave":after},
                                    sp_dma={"0/down": dict(fixed_input=("packed", 192, 224),
                                                           input_prepare=prepare)})
        split = join(ticks(7), "prep")
        obj, = (r for r in split.reservations if r.id.endswith(".input@0"))
        self.assertEqual((obj.acquire, obj.release), ("0/prep", "0/down"))
        ev = {e.id:e for e in split.model.graph.events}
        self.assertEqual(ev["0/prep"].writes, (obj.id,))
        self.assertEqual(ev["0/down"].reads, (obj.id,))
        self.assertEqual(ev["0/prep"].reads, ("0/up.output@0",))
        self.assertEqual(split.verify(split.witness), 18)
        for name in ("other", "absent"):
            with self.assertRaisesRegex(ValueError, "input preparation"):
                join(ticks(7), name)
        x = join(ticks(7))
        self.assertEqual(x.witness["0/transform"], Interval(5, 12))
        self.assertEqual(x.witness["0/read"], Interval(0, 9))
        self.assertEqual(x.verify(x.witness), 16)
        self.assertEqual(len(x.markers), 1)
        refs = {r.acquire:r for r in x.reservations}
        self.assertEqual(refs["0/gate"].release, "0/transform")
        self.assertEqual(refs["0/up"].release, "0/down")
        by = {e.id:e for e in x.model.graph.events}
        update = by["0/transform"]
        self.assertEqual(update.resources, ("cpu",))
        self.assertEqual(set(update.reads), {refs["0/up"].id, refs["0/gate"].id})
        self.assertEqual(update.writes, (refs["0/up"].id,))
        self.assertIn(refs["0/up"].id, by["0/down"].reads)
        for key, stamp in [("0/transform", Interval(4, 11)), ("0/ready", Interval(9, 10)),
                           ("0/transform", Interval(5, 11))]:
            with self.assertRaises(ValueError):
                x.verify({**x.witness, key:stamp})
        self.assertIn("0/transform", join(None).markers)
        # A stale in-place binding cannot read an earlier preparation.
        p.bindings["up"]["fixed_result"] = (144, 160, "transform", "missing")
        with self.assertRaisesRegex(ValueError, "in-place"):
            join(ticks(7))
        p.transfers = (gu[0], down, gu[1])
        with self.assertRaisesRegex(ValueError, "order"):
            join(ticks(7))
        p.transfers = (*gu, down)
        p.graph = Graph(tuple(replace(e, prerequisites=("read",)) if e.id == "ready" else e
                              for e in events), complete=True)
        with self.assertRaisesRegex(ValueError, "interior edge"):
            join(ticks(7))

    def test_partial_head_flush_and_exact_capacity(self):
        from whole_token_v6 import _score_slices
        def wave(widths, scans):
            requests, bindings, first = [], {}, 0
            for index, rows in enumerate(widths):
                use = str(index)
                requests.append(SimpleNamespace(band=SimpleNamespace(row=first), consumers=(use,)))
                bindings[use] = dict(first=first, rows=rows, ordered_reduce=index in scans)
                first += rows
            return SimpleNamespace(requests=requests, model=SimpleNamespace(bindings=bindings))
        slices, final = _score_slices(wave([3, 3, 3, 1], {1, 3}), (128, 152))
        self.assertEqual(slices, {"0": (128, 140, "1"), "1": (140, 152, "1"),
                                  "2": (128, 140, final), "3": (140, 144, final)})
        self.assertEqual(final, "head.final_scan")
        self.assertIsNone(_score_slices(wave([3, 3], {1}), (128, 152))[1])
        with self.assertRaisesRegex(ValueError, "reduction"):
            _score_slices(wave([3, 3], {0, 1}), (128, 152))
        with self.assertRaisesRegex(ValueError, "extent"):
            _score_slices(wave([3, 4], {1}), (128, 152))


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
