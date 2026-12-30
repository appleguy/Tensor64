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
        nm = dict(projection_input=(0x1000, 0x1600))
        def activation(role, width):
            return _activation(nm, SimpleNamespace(layer=2, role=role), 'q8', width,
                               dict(Q8_ACTIVATION_ADDR=2048, Q8_ACTIVATION_BYTES=512),
                               dict(activation=(2048, 2560)))
        meta, lease = activation('q', 768)
        self.assertEqual(lease, activation('k', 768)[1])
        self.assertNotEqual(lease, activation('v', 768)[1])
        self.assertEqual(meta['dma'], ((4096,2048,512), (4608,2048,512), (5120,2048,512)))
        self.assertEqual(meta['writeback'], ((4096, 5632),))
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
