import unittest
from dataclasses import replace

from codesign.tick_e2e.event_ir import Graph
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.token_sequence import compile_sequence


class TokenSequenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = compile_sequence(Spec.from_dict(supported()), 2)
        cls.events = {event.id: event for event in cls.graph.events}

    def test_cross_token_dependencies(self):
        for current, prior in [('token.begin', 'token.bookkeeping_and_sync'),
                               ('token.input_id', 'token.sample_t75'),
                               ('token.input_history', 'token.history_observe'),
                               ('token.prior_routes_published', 'token.next_routes_published')]:
            self.assertIn('t0.' + prior, self.events['t1.' + current].prerequisites)
        self.assertEqual(len([e for e in self.graph.events if e.operation == 'pi_weight']), 40)
        self.assertEqual(len([lease for lease in self.graph.leases if lease.region.startswith('ring')]), 40)
        self.assertFalse(self.graph.complete)

    def test_ring_rotation_and_safety(self):
        self.assertEqual(self.events['t0.load09.shared'].writes, ('ring0.shared@3',))
        self.assertEqual(self.events['t1.load00.shared'].writes, ('ring1.shared@3',))
        self.assertIn('ring1.shared@3', self.events['t1.p00.q.execute'].reads)
        # Cross-token overwrite with a forged lifetime is rejected.
        leases = list(self.graph.leases)
        i = next(i for i, lease in enumerate(leases) if lease.acquire == 't1.load00.shared')
        leases[i] = replace(leases[i], generation=2)
        with self.assertRaises(ValueError):
            Graph(self.graph.events, tuple(leases))

    def test_raw_scratch_generation_spans_tokens(self):
        leases = [l for l in self.graph.leases if l.region == 'scratch.raw']
        self.assertEqual([l.generation for l in leases], list(range(len(leases))))
        second = next(i for i, l in enumerate(leases) if l.acquire.startswith('t1.'))
        self.assertTrue(leases[second - 1].release.startswith('t0.'))
        self.assertIn(f'scratch.raw@{second}', self.events[leases[second].acquire].writes)
        events = tuple(replace(e, prerequisites=()) if e.id in ('t1.token.begin', 't1.token.input_id', 't1.token.input_history',
                                   't1.token.prior_routes_published') else e
                       for e in self.graph.events)
        with self.assertRaisesRegex(ValueError, 'region reused before prior release'):
            Graph(events, self.graph.leases, omissions=self.graph.omissions)

    def test_kdots_reuse_across_tokens(self):
        leases = [l for l in self.graph.leases if l.region == 'scratch.kdots']
        self.assertEqual(80, len(leases))
        self.assertEqual(list(range(80)), [l.generation for l in leases])
        self.assertIn('scratch.kdots@40', self.events['t1.p00.attention.key0.unpack'].writes)
        self.assertIn('scratch.kdots@41', self.events['t1.p00.eg.execute'].writes)

    def test_sd_rows_reused_only_after_prior_token(self):
        graph = compile_sequence(Spec.from_dict(supported()), 2, sd_job=True)
        events = {e.id: e for e in graph.events}
        for i in range(8):
            leases = [l for l in graph.leases if l.region == f'sd.row{i}']
            self.assertEqual([0, 1], [l.generation for l in leases])
            self.assertEqual(f't0.token.engram_apply', leases[0].release)
            self.assertEqual((f'sd.row{i}@1',), events[f't1.token.sd_read{i}'].writes)
        events = tuple(replace(e, prerequisites=()) if e.id in
                       ('t1.token.begin', 't1.token.input_id', 't1.token.input_history',
                        't1.token.prior_routes_published') else e for e in graph.events)
        with self.assertRaisesRegex(ValueError, 'region reused before prior release'):
            Graph(events, graph.leases, omissions=graph.omissions)
        with self.assertRaises(TypeError):
            compile_sequence(Spec.from_dict(supported()), 1, sd_job=1)

    def test_input_row_reuse_across_distinct_tokens(self):
        graph = compile_sequence(Spec.from_dict(supported()), 2, sd_job=True,
                                 input_rows=((0x1000fff0, 0), (0x1000fff0, 1)))
        events = {e.id: e for e in graph.events}
        self.assertEqual([0, 1], [l.generation for l in graph.leases if l.region == 'input.row'])
        self.assertEqual(16, events['t0.token.input_pi_chunk0'].size.value)
        self.assertEqual(272, events['t1.token.input_pi_chunk0'].size.value)
        self.assertEqual(('input.row@1',), events['t1.token.input_pi_chunk0'].writes)
        self.assertIn('sd.row0@1', events['t1.token.sd_read0'].writes)
        with self.assertRaises(ValueError):
            compile_sequence(Spec.from_dict(supported()), 2, input_rows=((0x10000000, 0),))

    def test_primary_cache_hit_follows_prior_row_and_repeated_hits(self):
        rows = ((0x1000fff0, 0), (0x1000fff0, 0), (0x1000fff0, 0), (0x1000fff0, 1))
        graph = compile_sequence(Spec.from_dict(supported()), 4, input_rows=rows,
                                 reuse_input_cache=True, sd_job=True)
        events = {e.id: e for e in graph.events}
        for i in (1, 2):
            cached = events[f't{i}.token.input_cached_row']
            self.assertEqual('fence', cached.operation)
            self.assertIn(f't{i-1}.token.input_decode', cached.prerequisites)
            self.assertEqual('fence', events[f't{i}.token.input_pi'].operation)
        self.assertEqual('input_pi_chunk', events['t3.token.input_pi_chunk0'].operation)
        self.assertEqual([0, 1, 2, 3], [l.generation for l in graph.leases if l.region == 'input.row'])
        self.assertIn('input priority release and SD/IRQ policy alternatives', graph.omissions)
        with self.assertRaises(ValueError):
            compile_sequence(Spec.from_dict(supported()), 2, reuse_input_cache=True)

    def test_polled_idle_handoff_across_misses_and_hits(self):
        rows = ((0x1000fff0, 0), (0x1000fff0, 0), (0x1000fff0, 1))
        graph = compile_sequence(Spec.from_dict(supported()), 3, input_rows=rows,
                                 reuse_input_cache=True, sd_job=True, input_handoff='polled_idle')
        events = {event.id: event for event in graph.events}
        for i in (0, 2):
            check = f't{i}.token.input_polled_idle_check'
            self.assertEqual((f't{i}.token.sd_compute_lbas',), events[check].prerequisites)
            self.assertEqual((check,), events[f't{i}.token.sd_job_begin'].prerequisites)
            self.assertIn(f't{i}.token.input_decode', events[f't{i}.load00.shared'].prerequisites)
            self.assertNotIn(f't{i}.token.input_chain_restore', events)
        self.assertIn('t1.token.input_cached_row', events)
        self.assertNotIn('t1.token.input_polled_idle_check', events)
        with self.assertRaises(ValueError):
            compile_sequence(Spec.from_dict(supported()), 1, input_handoff='polled_idle')
        with self.assertRaises(ValueError):
            compile_sequence(Spec.from_dict(supported()), 1, input_handoff='pending')

    def test_priority_release_across_hits_and_misses(self):
        rows = ((0x1000fff0, 0), (0x1000fff0, 0), (0x1000fff0, 1), (0x1000fff0, 1))
        graph = compile_sequence(Spec.from_dict(supported()), 4, input_rows=rows,
                                 reuse_input_cache=True, cache_hit_priority=True, sd_job=True)
        events = {e.id: e for e in graph.events}
        for i in (1, 3):
            release = f't{i}.token.input_priority_release'
            self.assertEqual((f't{i}.token.input_decode',), events[release].prerequisites)
            self.assertIn(release, events[f't{i}.token.sd_job_begin'].prerequisites)
            self.assertIn(release, events[f't{i}.load00.shared'].prerequisites)
        for i in (0, 2):
            self.assertNotIn(f't{i}.token.input_priority_release', events)
        self.assertIn('input priority behavior on cache misses and alternate policies', graph.omissions)
        with self.assertRaises(ValueError):
            compile_sequence(Spec.from_dict(supported()), 1, cache_hit_priority=True)
        with self.assertRaises(TypeError):
            compile_sequence(Spec.from_dict(supported()), 1, cache_hit_priority=1)

    def test_resident_assets_span_the_sequence_without_reload(self):
        graph = compile_sequence(Spec.from_dict(supported()), 2, resident_assets=True)
        events = {e.id: e for e in graph.events}
        for asset, command in (('head_a', 'rank_a'), ('head_b', 'rank_b'),
                               ('engram', 'engram_projection')):
            leases = [l for l in graph.leases if l.region == 'resident.' + asset]
            self.assertEqual(1, len(leases))
            self.assertEqual('t0.token.asset_ready.' + asset, leases[0].acquire)
            self.assertEqual('t1.token.' + command + '.execute', leases[0].release)
            self.assertIn('resident.' + asset + '@0', events['t0.token.' + command + '.execute'].reads)
            self.assertIn('resident.' + asset + '@0', events['t1.token.' + command + '.execute'].reads)
            self.assertEqual('fence', events['t1.token.asset_ready.' + asset].operation)
            self.assertIn('t0.token.asset_ready.' + asset, events['t1.token.asset_ready.' + asset].prerequisites)
        router = next(l for l in graph.leases if l.region == 'resident.router')
        self.assertEqual('t0.token.asset_ready.router', router.acquire)
        self.assertEqual('t1.token.router_next', router.release)
        self.assertIn('resident.router@0', events['t1.token.router_next'].reads)
        self.assertFalse(graph.complete)
        leases = list(graph.leases)
        idx = next(i for i, l in enumerate(leases) if l.region == 'resident.head_a')
        leases[idx] = replace(leases[idx], release='t0.token.rank_a.execute')
        with self.assertRaisesRegex(ValueError, 'access outside lease lifetime'):
            Graph(graph.events, tuple(leases), omissions=graph.omissions)

    def test_invalid(self):
        spec = Spec.from_dict(supported())
        for count in (0, -1, True):
            with self.assertRaises(ValueError):
                compile_sequence(spec, count)


if __name__ == '__main__':
    unittest.main()
