import json
import unittest

from .event_ir import Event, Graph
from .inventory import Quantity
from .replay import replay, perfetto_json
from .spec import UnpricedService
from .service_catalog import price_graph, pi_v2_ticks, G3_PI_SOURCE


class ReplayTest(unittest.TestCase):
    def test_arbitration_and_dependencies(self):
        def e(key, deps=(), resources=('cpu',)):
            return Event(key, 'work', deps, resources, 'test', 'work')
        graph = Graph((e('b'), e('a'), e('c', ('a',), ('rsp',))), complete=True)
        price = {'work': Quantity(3, 'cp0_tick', 'test', 'fixture')}
        spans = replay(graph, price)
        self.assertEqual([(s.event_id, s.start, s.end) for s in spans],
                         [('a', 0, 3), ('b', 3, 6), ('c', 3, 6)])
        self.assertEqual(spans[1].wait_reason, 'resource')
        self.assertEqual(len(json.loads(perfetto_json(spans, 1))['traceEvents']), 3)
        with self.assertRaises(UnpricedService):
            replay(graph, {})

    def test_catalog_event_prices_preserve_distinct_shared_service(self):
        byte = lambda n: Quantity(n, 'byte', 'test', 'fixture')
        graph = Graph((
            Event('small', 'pi_weight', (), ('pi',), G3_PI_SOURCE, 'shared', byte(512)),
            Event('large', 'pi_weight', ('small',), ('pi',), G3_PI_SOURCE, 'shared', byte(1024)),
        ), complete=True)
        catalog = price_graph(graph)
        spans = replay(graph, {}, event_prices=catalog.prices)
        self.assertEqual([(s.event_id, s.end - s.start) for s in spans],
                         [('small', pi_v2_ticks(512)), ('large', pi_v2_ticks(1024))])
        with self.assertRaises(UnpricedService):
            replay(graph, {}, event_prices={'small': catalog.prices['small']})
        with self.assertRaises(ValueError):
            replay(graph, {'shared': catalog.prices['small']}, event_prices=catalog.prices)

    def test_interrupt_preempts_and_fences_completion(self):
        q = lambda n: Quantity(n, 'cp0_tick', 'test', 'fixture')
        graph = Graph((
            Event('main', 'work', (), ('cpu',), 'test', 'main', interruptible_at=(1,)),
            Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
            Event('irq', 'interrupt', ('pi',), ('cpu',), 'test', 'irq',
                  kind='isr', triggered_by='pi', priority=1),
            Event('next', 'issue', ('pi',), ('rsp',), 'test', 'next'),
        ), complete=True)
        spans = replay(graph, {k: q(v) for k, v in [('main', 100), ('pi', 30), ('irq', 20), ('next', 1)]})
        self.assertEqual([(s.event_id, s.start, s.end) for s in spans if s.event_id in ('main', 'irq')],
                         [('main', 0, 30), ('irq', 30, 50), ('main', 50, 120)])
        self.assertEqual(next(s.start for s in spans if s.event_id == 'next'), 50)

    def test_atomic_and_alternatives(self):
        q = lambda n: Quantity(n, 'cp0_tick', 'test', 'fixture')
        graph = Graph((
            Event('main', 'work', (), ('cpu',), 'test', 'main'),
            Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
            Event('irq', 'interrupt', ('pi',), ('cpu',), 'test', 'irq',
                  kind='isr', triggered_by='pi', priority=1),
            Event('cart', 'transfer', (), ('pi',), 'test', 'cart', alt_group='path', alt_choice='cart'),
            Event('resident', 'resident', (), (), 'test', alt_group='path', alt_choice='resident'),
            Event('end', 'end', ('cart', 'resident'), (), 'test'),
        ), complete=True)
        prices = {k: q(v) for k, v in [('main', 100), ('pi', 30), ('irq', 20), ('cart', 70)]}
        spans = replay(graph, prices, choices={'path': 'resident'})
        irq = next(s for s in spans if s.event_id == 'irq')
        self.assertEqual((irq.start, irq.end, irq.wait_reason), (100, 120, 'isr_blocked_by_atomic'))
        self.assertEqual(next(s.start for s in spans if s.event_id == 'end'), 0)
        cart = replay(graph, prices, choices={'path': 'cart'})
        self.assertGreater(next(s.start for s in cart if s.event_id == 'end'), 0)
        with self.assertRaises(ValueError):
            replay(graph, prices)

    def test_same_tick_isr_priority(self):
        q = lambda n: Quantity(n, 'cp0_tick', 'test', 'fixture')
        graph = Graph((
            Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
            Event('first', 'work', (), ('cpu',), 'test', 'first'),
            Event('second', 'work', ('first',), ('cpu',), 'test', 'second'),
            Event('irq', 'interrupt', ('pi',), ('cpu',), 'test', 'irq',
                  kind='isr', triggered_by='pi', priority=1),
        ), complete=True)
        prices = {k: q(v) for k, v in [('pi', 30), ('first', 30), ('second', 1), ('irq', 20)]}
        spans = replay(graph, prices)
        self.assertEqual(next(s.start for s in spans if s.event_id == 'irq'), 30)
        self.assertEqual(next(s.start for s in spans if s.event_id == 'second'), 50)
        self.assertEqual(spans, replay(graph, prices))

    def test_historical_g3_replay_exact_ticks_and_no_overlap(self):
        from .historical_replay import validate_historical_g3_replay
        res = validate_historical_g3_replay()
        self.assertEqual(res['status'], 'VALIDATED')
        self.assertEqual(res['mismatches'], 0)
        self.assertEqual(res['events'], 11135)
        self.assertEqual(res['makespan_ticks'], 38334374)
        self.assertAlmostEqual(res['replay_ms'], 817.800, places=3)
        self.assertFalse(res['resource_overlap'])
        self.assertEqual(res['leases_count'], 20)

    def test_historical_holdout_frozen_predictions_preserved(self):
        from .historical_replay import validate_all_historical_holdouts
        holdouts = validate_all_historical_holdouts()
        self.assertEqual(len(holdouts), 8)
        expected_ms = {
            'pass26': 817.800,
            'pass22_fence': 842.956,
            'pass24_guard': 842.956,
            'pass25_regions': 842.956,
            'pass23_priority': 842.956,
            'paired_unfenced': 822.428,
            'paired_fence': 818.471,
            'paired_ffn_tile': 817.800,
        }
        for name, exp in expected_ms.items():
            self.assertIn(name, holdouts)
            self.assertEqual(holdouts[name]['status'], 'VALIDATED')
            self.assertEqual(holdouts[name]['mismatches'], 0)
            self.assertAlmostEqual(holdouts[name]['replay_ms'], exp, places=3)

    def test_perfetto_full_token_export(self):
        from .historical_replay import replay_historical_g3, export_full_token_perfetto
        spans, _ = replay_historical_g3()
        trace_json = export_full_token_perfetto(spans)
        trace = json.loads(trace_json)
        self.assertIn('traceEvents', trace)
        events = trace['traceEvents']
        self.assertGreaterEqual(len(events), len(spans))
        # Ensure all required Perfetto fields exist and durations are nonnegative
        for ev in events:
            self.assertIn('name', ev)
            self.assertEqual(ev['ph'], 'X')
            self.assertIn('pid', ev)
            self.assertIn('tid', ev)
            self.assertGreaterEqual(ev['ts'], 0)
            self.assertGreaterEqual(ev['dur'], 0)
        # Check max timestamp reaches full makespan
        max_ts_ms = max(ev['ts'] + ev['dur'] for ev in events) / 1000
        self.assertAlmostEqual(max_ts_ms, 817.800, places=3)

    def test_sft_a_heldout_comparison(self):
        from .historical_replay import compare_sft_a_console_pi_split
        comp = compare_sft_a_console_pi_split()
        self.assertEqual(comp['physical_run']['tokens'], 128)
        self.assertAlmostEqual(comp['physical_run']['mean_ms_per_token'], 783.779, places=2)
        self.assertTrue(comp['all_sequence_predictions_within_3pct'])
        pi = comp['pi_split_analysis']
        self.assertAlmostEqual(pi['observed_chain_active_ms'], 715.658, places=2)
        self.assertAlmostEqual(pi['modeled_weight_pi_ms'], 712.873, places=2)
        self.assertLess(abs(pi['active_window_gap_pct']), 1.0)

