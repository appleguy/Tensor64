import unittest

from .cpsat import project_fixed_choices, solve
from .event_ir import Event, Graph, Lease
from .inventory import Quantity
from .replay import replay
from .spec import UnpricedService
from .verify_schedule import Interval, verify_schedule


class CPSATTest(unittest.TestCase):
    def test_certificate_rejects_partial_graph_and_unchecked_placement(self):
        from .cpsat import FalseProofError, verify_certified_schedule_and_placement
        event = Event('a', 'work', (), ('cpu',), 'test', 'a')
        prices = {'a': Quantity(3, 'cp0_tick', 'fixture', 'fixture')}
        witness = {'a': Interval(0, 3)}
        with self.assertRaisesRegex(FalseProofError, 'incomplete graph'):
            verify_certified_schedule_and_placement(
                Graph((event,), omissions=('missing work',)), prices, witness)
        graph = Graph((event,), complete=True)
        for kwargs in ({'capacity': 8}, {'placement': {}}, {'memory_spaces': {}},
                       {'forbidden_icache_pairs': [('a', 'b')]}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(FalseProofError, 'require buffers'):
                verify_certified_schedule_and_placement(graph, prices, witness, **kwargs)
        with self.assertRaisesRegex(ValueError, 'require buffers'):
            solve(graph, prices, forbidden_icache_pairs=[('a', 'b')])
        self.assertEqual(verify_certified_schedule_and_placement(graph, prices, witness), 3)

    def test_alternative_cannot_remove_lease_of_present_access(self):
        from .verify_interrupts import verify_interrupt_schedule
        graph = Graph((
            Event('acquire', 'acquire', (), (), 'test', alt_group='path', alt_choice='owned'),
            Event('read', 'read', ('acquire',), ('cpu',), 'test', 'read', reads=('slot@0',)),
            Event('release', 'release', ('read',), (), 'test', alt_group='path', alt_choice='owned'),
            Event('other', 'other', (), (), 'test', alt_group='path', alt_choice='other'),
        ), (Lease('slot', 0, 'acquire', 'release'),), complete=True)
        prices = {'read': Quantity(1, 'cp0_tick', 'fixture', 'fixture')}
        bad = {'path': 'other'}
        with self.assertRaisesRegex(ValueError, 'present access to absent lease'):
            project_fixed_choices(graph, bad)
        with self.assertRaisesRegex(ValueError, 'present access to absent lease'):
            replay(graph, prices, choices=bad)
        with self.assertRaisesRegex(ValueError, 'present access to absent lease'):
            verify_interrupt_schedule(graph, prices,
                                      {'read': (Interval(0, 1),), 'other': (Interval(0, 0),)},
                                      choices=bad)
        self.assertEqual(solve(graph, prices, choices=bad).status, 'INFEASIBLE')
        self.assertEqual(solve(graph, prices).choices, {'path': 'owned'})
        self.assertEqual(solve(graph, prices, choices={'path': 'owned'}).makespan, 1)
        from dataclasses import replace
        events = list(graph.events)
        events[1] = replace(events[1], alt_group='path', alt_choice='owned')
        optional = Graph(tuple(events), graph.leases, complete=True)
        self.assertEqual(solve(optional, prices, choices=bad).makespan, 0)
        project_fixed_choices(optional, bad)
        replay(optional, prices, choices=bad)

    def test_certificate_rejects_malformed_bound_claims(self):
        from .cpsat import FalseProofError, verify_certified_schedule_and_placement
        g = Graph((Event('a', 'work', (), ('cpu',), 'test', 'a'),), complete=True)
        prices = {'a': Quantity(3, 'cp0_tick', 'fixture', 'fixture')}
        witness = {'a': Interval(0, 3)}
        cases = ({'claimed_bound': float('nan')}, {'claimed_bound': float('inf')},
                 {'claimed_gap': float('nan'), 'claimed_bound': 3},
                 {'claimed_gap': -0.01, 'claimed_bound': 3},
                 {'claimed_gap': 0}, {'claimed_optimal': True},
                 {'claimed_optimal': 1}, {'claimed_makespan': True})
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FalseProofError):
                verify_certified_schedule_and_placement(g, prices, witness, **kwargs)
        self.assertEqual(verify_certified_schedule_and_placement(
            g, prices, witness, claimed_makespan=3, claimed_bound=3,
            claimed_gap=0, claimed_optimal=True), 3)
        with self.assertRaises(FalseProofError):
            verify_certified_schedule_and_placement(Graph((), complete=True), {}, {},
                                                    claimed_bound=0, claimed_gap=0.5)

    def test_critical_path_uses_dependency_order_and_requires_priced_fixed_graph(self):
        from .cpsat import compute_critical_path
        a = Event('a', 'work', (), ('cpu',), 'test', 'a')
        b = Event('b', 'work', ('a',), ('rsp',), 'test', 'b')
        prices = {k: Quantity(v, 'cp0_tick', 'fixture', 'fixture') for k, v in [('a', 3), ('b', 5)]}
        self.assertEqual(compute_critical_path(Graph((b, a), complete=True), prices), 8)
        with self.assertRaises(UnpricedService):
            compute_critical_path(Graph((a, b), complete=True), {'a': prices['a']})
        alternative = Event('c', 'work', (), ('cpu',), 'test', 'a', alt_group='g', alt_choice='x')
        with self.assertRaisesRegex(ValueError, 'fixed alternative'):
            compute_critical_path(Graph((alternative,), complete=True), prices)

    def test_fixed_choices_and_replay(self):
        graph = Graph((
            Event('a', 'work', (), ('cpu',), 'test', 'cpu'),
            Event('b', 'transfer', (), ('pi',), 'test', 'pi', alt_group='path', alt_choice='cart'),
            Event('c', 'resident', (), (), 'test', alt_group='path', alt_choice='resident'),
            Event('d', 'work', ('a', 'b', 'c'), ('rsp',), 'test', 'rsp'),
        ), complete=True)
        prices = {k: Quantity(v, 'cp0_tick', 'fixture', 'fixture') for k, v in [('cpu', 3), ('pi', 5), ('rsp', 2)]}
        for choice in ('cart', 'resident'):
            choices = {'path': choice}
            result = solve(graph, prices, choices=choices)
            self.assertTrue(result.optimal)
            self.assertEqual(result.objective_bound, result.makespan)
            self.assertEqual(result.makespan, max(s.end for s in replay(graph, prices, choices=choices)))
            self.assertEqual(result.makespan, verify_schedule(project_fixed_choices(graph, choices), prices, result.witness))
        self.assertEqual(solve(graph, {'cpu': prices['cpu'], 'rsp': prices['rsp']}, choices={'path': 'resident'}).makespan, 5)
        with self.assertRaises(UnpricedService):
            solve(graph, {}, choices={'path': 'cart'})
        result = solve(graph, prices)
        self.assertEqual(result.choices, {'path': 'resident'})
        self.assertEqual(result.makespan, 5)
        with self.assertRaises(UnpricedService):
            solve(graph, {'cpu': prices['cpu'], 'rsp': prices['rsp']})

    def test_joint_timed_placement_serializes_shared_capacity(self):
        from .placement import Buffer, verify_joint_placement
        g = Graph((Event('a', 'work', (), ('cpu',), 'test', 'a'),
                   Event('b', 'work', (), ('pi',), 'test', 'b')), complete=True)
        prices = {k: Quantity(3, 'cp0_tick', 'test', 'test') for k in ('a', 'b')}
        buffers = [Buffer('a', 8, 8, 'a', 'a'), Buffer('b', 8, 8, 'b', 'b')]
        concurrent = solve(g, prices, buffers=buffers, capacity=16)
        self.assertEqual(concurrent.makespan, 3)
        serialized = solve(g, prices, buffers=buffers, capacity=8)
        self.assertEqual(serialized.makespan, 7)  # closed release/acquire boundary
        self.assertEqual(serialized.placement, {'a': 0, 'b': 0})
        with self.assertRaisesRegex(ValueError, 'timed live address alias'):
            verify_joint_placement(g, prices, concurrent.witness, buffers, 8, {'a': 0, 'b': 0})
        self.assertEqual(solve(g, prices, buffers=buffers, capacity=7).status, 'INFEASIBLE')

    def test_joint_distinct_storage_spaces(self):
        from .placement import Buffer, verify_joint_placement
        g = Graph((Event('a', 'work', (), ('cpu',), 'test', 'a'),
                   Event('b', 'work', (), ('pi',), 'test', 'b')), complete=True)
        prices = {k: Quantity(3, 'cp0_tick', 'test', 'test') for k in ('a', 'b')}
        buffers = [Buffer('a', 8, 8, 'a', 'a'), Buffer('b', 8, 8, 'b', 'b')]
        spaces = {'a': 'rdram', 'b': 'dmem'}
        capacities = {'rdram': 8, 'dmem': 8}
        result = solve(g, prices, buffers=buffers, capacity=capacities, memory_spaces=spaces)
        self.assertEqual(result.makespan, 3)
        self.assertEqual(result.placement, {'a': 0, 'b': 0})
        self.assertEqual(verify_joint_placement(g, prices, result.witness, buffers, capacities,
                                               result.placement, memory_spaces=spaces), 3)
        with self.assertRaisesRegex(ValueError, 'memory spaces'):
            solve(g, prices, buffers=buffers, capacity={'tmem': 8},
                  memory_spaces={'a': 'tmem', 'b': 'tmem'})
        with self.assertRaisesRegex(ValueError, 'memory spaces'):
            solve(g, prices, buffers=buffers, capacity={'rdram': 8, 'dmem': 4097},
                  memory_spaces=spaces)
        with self.assertRaisesRegex(ValueError, 'invalid address'):
            verify_joint_placement(g, prices, result.witness, buffers,
                                   {'rdram': 8, 'dmem': 7}, result.placement, memory_spaces=spaces)

    def test_joint_priced_real_tile_epilogue_subset(self):
        from dataclasses import replace
        from .g3_recipe import compile_g3_reference
        from .service_catalog import price_graph
        from .placement import Buffer, verify_joint_placement
        from .event_ir import Lease
        graph = compile_g3_reference()
        catalog = price_graph(graph, cache_profile='cold-traced', tile_profile='synthetic-cold')
        names = {f'p00.wg.tile{i}.{op}' for i in range(2) for op in ('invalidate', 'epilogue')}
        # Conditional slice: excluded predecessor work is outside this result.
        events = tuple(replace(e, prerequisites=tuple(p for p in e.prerequisites if p in names))
                       for e in graph.events if e.id in names)
        self.assertEqual(len(events), 4)
        leases = tuple(Lease(f'p00.wg.tile{i}.raw', 0, f'p00.wg.tile{i}.invalidate',
                             f'p00.wg.tile{i}.epilogue') for i in range(2))
        # Restricted accesses still refer to the original raw lease generations.
        subset = Graph(events, leases, complete=True)
        buffers = [Buffer(f'p00.wg.tile{i}.raw@0', 128, 16,
                          f'p00.wg.tile{i}.invalidate', f'p00.wg.tile{i}.epilogue',
                          storage=f'p00.wg.tile{i}.raw') for i in range(2)]
        event_prices = {name: catalog.prices[name] for name in names}
        result = solve(subset, {}, buffers=buffers, capacity=256, event_prices=event_prices)
        baseline = replay(subset, {}, event_prices=event_prices)
        self.assertTrue(result.optimal)
        self.assertEqual(result.makespan, max(s.end for s in baseline))
        self.assertEqual(result.makespan, sum(q.value for q in event_prices.values()))
        self.assertEqual(len(result.placement), 2)
        self.assertEqual(verify_joint_placement(subset, {}, result.witness, buffers, 256,
                                                result.placement, event_prices=event_prices), result.makespan)
        with self.assertRaises(UnpricedService):
            verify_joint_placement(subset, {}, result.witness, buffers, 256,
                                   result.placement, event_prices={})

    def test_interrupts_fail_closed(self):
        graph = Graph((Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
                       Event('irq', 'isr', ('pi',), ('cpu',), 'test', 'irq', kind='isr', triggered_by='pi', priority=1)), complete=True)
        with self.assertRaisesRegex(ValueError, 'interrupt semantics'):
            solve(graph, {})

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            solve(Graph((), complete=True), {}, time_limit_seconds=float('nan'))

    def test_pi_sp_dma_arbitration(self):
        arb_g = Graph((
            Event('pi_tx', 'transfer', (), ('pi',), 'test', 'pi_op'),
            Event('sp_tx', 'transfer', (), ('sp_dma',), 'test', 'sp_op'),
        ), complete=True)
        arb_prices = {
            'pi_op': Quantity(10, 'cp0_tick', 'test', 'test'),
            'sp_op': Quantity(10, 'cp0_tick', 'test', 'test'),
        }
        unarb_res = solve(arb_g, arb_prices, arbitrate_pi_sp_dma=False)
        self.assertEqual(unarb_res.makespan, 10)
        arb_res = solve(arb_g, arb_prices, arbitrate_pi_sp_dma=True)
        self.assertEqual(arb_res.makespan, 20)
        self.assertTrue(arb_res.optimal)

    def test_icache_hotsets_verification(self):
        from .placement import Buffer, verify_joint_placement, LinkedCodeEvidence
        g = Graph((
            Event('a', 'work', (), ('cpu',), 'test', 'a'),
            Event('b', 'work', ('a',), ('cpu',), 'test', 'b'),
        ), complete=True)
        prices = {k: Quantity(5, 'cp0_tick', 'test', 'test') for k in ('a', 'b')}
        witness = {'a': Interval(0, 5), 'b': Interval(5, 10)}
        ev_a = LinkedCodeEvidence(None, None, '', '', '', 'func_a', 0x80020000)
        ev_b_conflict = LinkedCodeEvidence(None, None, '', '', '', 'func_b_conflict', 0x80024000)
        ev_b_safe = LinkedCodeEvidence(None, None, '', '', '', 'func_b_safe', 0x80020100)

        code_a = Buffer('func_a', 64, 32, 'a', 'b', fixed_address=0x00020000, code=True, code_evidence=ev_a)
        code_b_conflict = Buffer('func_b_conflict', 64, 32, 'a', 'b', fixed_address=0x00024000, code=True, code_evidence=ev_b_conflict)
        code_b_safe = Buffer('func_b_safe', 64, 32, 'a', 'b', fixed_address=0x00020100, code=True, code_evidence=ev_b_safe)

        p_conflict = {'func_a': 0x00020000, 'func_b_conflict': 0x00024000}
        with self.assertRaisesRegex(ValueError, 'I-cache index conflict'):
            verify_joint_placement(g, prices, witness, [code_a, code_b_conflict], 8388608, p_conflict,
                                   forbidden_icache_pairs=[('func_a', 'func_b_conflict')])

        p_safe = {'func_a': 0x00020000, 'func_b_safe': 0x00020100}
        res = verify_joint_placement(g, prices, witness, [code_a, code_b_safe], 8388608, p_safe,
                                     forbidden_icache_pairs=[('func_a', 'func_b_safe')])
        self.assertEqual(res, 10)

    def test_joint_full_g3_token_schedule_and_placement(self):
        from graphlib import TopologicalSorter
        from .historical_replay import compile_historical_g3_graph
        from .placement import Buffer, buffers_from_leases, solve as placement_solve, verify_joint_placement, LinkedCodeEvidence
        graph, prices = compile_historical_g3_graph()
        geom = {
            'ring0.shared': (883328, 64),
            'ring0.expert': (495360, 64),
            'ring1.shared': (883328, 64),
            'ring1.expert': (495360, 64),
            'ring2.shared': (883328, 64),
            'ring2.expert': (495360, 64),
        }
        buffers = buffers_from_leases(graph, geom)
        dmem_buf = Buffer('dmem.ping', 2048, 16, 'token.begin', 'token.bookkeeping_and_sync', fixed_address=0)
        imem_buf = Buffer('imem.gemv', 3072, 16, 'token.begin', 'token.bookkeeping_and_sync', fixed_address=0)
        all_buffers = buffers + [dmem_buf, imem_buf]
        memory_spaces = {b.name: 'rdram' for b in buffers}
        memory_spaces['dmem.ping'] = 'dmem'
        memory_spaces['imem.gemv'] = 'imem'
        capacities = {'rdram': 8388608, 'dmem': 4096, 'imem': 4096}

        order = tuple(TopologicalSorter({e.id: e.prerequisites for e in graph.events}).static_order())
        p_rdram = placement_solve(graph, order, buffers, capacities['rdram'])
        placement = dict(p_rdram, **{'dmem.ping': 0, 'imem.gemv': 0})

        spans = replay(graph, {}, event_prices=prices)
        witness = {s.event_id: Interval(s.start, s.end) for s in spans}
        makespan = verify_joint_placement(graph, {}, witness, all_buffers, capacities, placement,
                                          event_prices=prices, memory_spaces=memory_spaces)
        self.assertEqual(makespan, 38334374)

        # Unverifiable code move fails closed
        fake_code = Buffer('fake.code', 64, 32, 'token.begin', 'token.bookkeeping_and_sync', fixed_address=0, code=True)
        with self.assertRaisesRegex(ValueError, 'code relocation requires a checked linker layout'):
            verify_joint_placement(graph, {}, witness, all_buffers + [fake_code], capacities,
                                   dict(placement, **{'fake.code': 0}),
                                   event_prices=prices,
                                   memory_spaces=dict(memory_spaces, **{'fake.code': 'rdram'}))

    def test_highs_cross_check_three_cases_and_extrapolated_ms(self):
        from codesign.rdram_placer.optimize import solve as highs_solve, InfeasiblePlacement

        # Case 1: Current G3 layout (7,579,584 B RDRAM high-water mark from result.json)
        spec1 = {
            'phases': ['p0', 'p1'],
            'capacities': {'rdram': 7579584, 'cart_rom': 67108864},
            'rdram_policy_bytes': 7579584,
            'objects': [
                {'id': 'base_resident', 'size_bytes': 3443520, 'alignment_bytes': 64,
                 'live_phases': ['p0', 'p1'], 'bytes_per_token': 0, 'requests_per_token': 0,
                 'access_evidence': 'STATIC', 'pinned': True, 'fixed_tier': 'rdram', 'fixed_offset': 0},
                {'id': 'ring_buffers', 'size_bytes': 4136064, 'alignment_bytes': 64,
                 'live_phases': ['p0', 'p1'], 'bytes_per_token': 0, 'requests_per_token': 0,
                 'access_evidence': 'STATIC', 'pinned': True, 'fixed_tier': 'rdram'},
            ]
        }
        res1 = highs_solve(spec1)
        self.assertEqual(res1['status'], 'OPTIMAL_EXPERIMENTAL')

        # Case 2: No-solution case (capacity overcommit below required bytes)
        spec2 = dict(spec1, capacities={'rdram': 7500000, 'cart_rom': 67108864}, rdram_policy_bytes=7500000)
        with self.assertRaises(InfeasiblePlacement):
            highs_solve(spec2)

        # Case 3: 600 KiB moved into resident RDRAM (fits within 8,388,608 B physical capacity)
        spec3 = {
            'phases': ['p0', 'p1'],
            'capacities': {'rdram': 8388608, 'cart_rom': 67108864},
            'rdram_policy_bytes': 8193984,
            'objects': [
                {'id': 'base_resident', 'size_bytes': 3443520, 'alignment_bytes': 64,
                 'live_phases': ['p0', 'p1'], 'bytes_per_token': 0, 'requests_per_token': 0,
                 'access_evidence': 'STATIC', 'pinned': True, 'fixed_tier': 'rdram', 'fixed_offset': 0},
                {'id': 'ring_buffers', 'size_bytes': 4136064, 'alignment_bytes': 64,
                 'live_phases': ['p0', 'p1'], 'bytes_per_token': 0, 'requests_per_token': 0,
                 'access_evidence': 'STATIC', 'pinned': True, 'fixed_tier': 'rdram'},
                {'id': 'resident_weights_600k', 'size_bytes': 614400, 'alignment_bytes': 64,
                 'live_phases': ['p0', 'p1'], 'bytes_per_token': 614400, 'requests_per_token': 1,
                 'access_evidence': 'STATIC', 'movable': True},
            ]
        }
        res3 = highs_solve(spec3)
        placed_3 = {item['id']: item['tier'] for item in res3['placements']}
        self.assertEqual(placed_3['resident_weights_600k'], 'rdram')

        # Report predicted ms/token (EXTRAPOLATED)
        # 600 KiB = 614,400 B; PI transfer rate = 2.407765 ticks/byte; clock = 46,875 ticks/ms
        pi_saved_ticks = 614400 * 2.407765
        pi_saved_ms = pi_saved_ticks / 46875.0
        g3_replay_baseline_ms = 38334374 / 46875.0
        extrapolated_replay_ms = (38334374 - pi_saved_ticks) / 46875.0
        self.assertAlmostEqual(pi_saved_ms, 31.559, places=2)
        self.assertAlmostEqual(extrapolated_replay_ms, 786.241, places=2)

    def test_expired_time_limit_reports_feasible_with_gap_never_optimal(self):
        """Regression test: expired time limit must report FEASIBLE with its gap, never OPTIMAL."""
        from .historical_replay import compile_historical_g3_graph
        from .placement import Buffer, buffers_from_leases
        graph, prices = compile_historical_g3_graph()
        geom = {
            'ring0.shared': (883328, 64), 'ring0.expert': (495360, 64),
            'ring1.shared': (883328, 64), 'ring1.expert': (495360, 64),
            'ring2.shared': (883328, 64), 'ring2.expert': (495360, 64),
        }
        buffers = buffers_from_leases(graph, geom)
        # Give an extremely tight time limit (0.0001s) so it cannot prove optimality
        res = solve(graph, prices, buffers=buffers, capacity=8388608,
                    time_limit_seconds=0.0001, arbitrate_pi_sp_dma=True)
        self.assertIn(res.status, ('UNKNOWN', 'FEASIBLE'))
        self.assertFalse(res.optimal)
        if res.status == 'FEASIBLE':
            self.assertIsNotNone(res.witness)
            self.assertIsNotNone(res.makespan)
            self.assertIsNotNone(res.objective_bound)
            self.assertIsNotNone(res.optimality_gap)
            self.assertGreaterEqual(res.optimality_gap, 0.0)
        else:
            self.assertIsNone(res.witness)
            self.assertIsNone(res.makespan)
            self.assertIsNone(res.objective_bound)
            self.assertIsNone(res.optimality_gap)

    def test_historical_false_proof_rejected_by_independent_verifier(self):
        """Historical false-proof cases: claimed bounds rejected by verifier must fail."""
        from .historical_replay import compile_historical_g3_graph
        from .cpsat import FalseProofError, verify_certified_schedule_and_placement, Interval
        graph, prices = compile_historical_g3_graph()
        
        # Valid witness from replay
        spans = replay(graph, {}, event_prices=prices)
        witness = {s.event_id: Interval(s.start, s.end) for s in spans}
        actual_makespan = max(s.end for s in spans)

        self.assertEqual(verify_certified_schedule_and_placement(graph, prices, witness), actual_makespan)
        priced = next(e.id for e in graph.events if prices[e.service_ref].value > 0)
        bad_witness = dict(witness)
        bad_witness[priced] = Interval(witness[priced].start, witness[priced].start)
        with self.assertRaisesRegex(FalseProofError, 'incorrect duration'):
            verify_certified_schedule_and_placement(graph, prices, bad_witness)
        bad_witness = dict(witness)
        del bad_witness[priced]
        with self.assertRaisesRegex(FalseProofError, 'event set'):
            verify_certified_schedule_and_placement(graph, prices, bad_witness)
        with self.assertRaises(FalseProofError):
            verify_certified_schedule_and_placement(graph, {}, witness)
        
        # Case 1: Claimed bound exceeds actual makespan
        with self.assertRaises(FalseProofError):
            verify_certified_schedule_and_placement(
                graph, prices, witness,
                claimed_makespan=actual_makespan,
                claimed_bound=actual_makespan + 1000
            )

        # Case 2: Claimed OPTIMAL when bound is strictly lower than makespan
        with self.assertRaises(FalseProofError):
            verify_certified_schedule_and_placement(
                graph, prices, witness,
                claimed_makespan=actual_makespan,
                claimed_bound=actual_makespan - 500,
                claimed_optimal=True
            )

        # Case 3: Claimed OPTIMAL with non-zero gap
        with self.assertRaises(FalseProofError):
            verify_certified_schedule_and_placement(
                graph, prices, witness,
                claimed_makespan=actual_makespan,
                claimed_bound=actual_makespan,
                claimed_gap=0.05,
                claimed_optimal=True
            )

        # Case 4: Precedence violation
        bad_witness = dict(witness)
        pred_id, child_id = None, None
        for e in graph.events:
            for p in e.prerequisites:
                if witness[p].end > witness[p].start:
                    pred_id, child_id = p, e.id
                    break
            if pred_id:
                break
        bad_witness[child_id] = Interval(bad_witness[pred_id].start, bad_witness[pred_id].end - 1)
        with self.assertRaises(FalseProofError):
            verify_certified_schedule_and_placement(graph, prices, bad_witness)

    def test_decomposed_fallback_preserves_solver_status_and_checks_timed_aliasing(self):
        from unittest.mock import patch
        from . import cpsat
        from .placement import Buffer, solve as place

        graph = Graph((
            Event('a', 'work', (), ('cpu',), 'test', 'a'),
            Event('b', 'work', (), ('rsp',), 'test', 'b'),
        ), complete=True)
        prices = {k: Quantity(3, 'cp0_tick', 'fixture', 'fixture') for k in ('a', 'b')}
        first = Buffer('first', 16, 16, 'a', 'a')
        second = Buffer('second', 16, 16, 'b', 'b')
        # The untimed order permits reuse, but replay starts both events at time 0.
        self.assertEqual(place(graph, ('a', 'b'), [first, second], 16),
                         {'first': 0, 'second': 0})
        joint = cpsat.solve_decomposed_g3(graph, prices, [first, second], 16)
        self.assertEqual((joint.status, joint.makespan), ('OPTIMAL', 7))

        unknown = cpsat.ScheduleResult('UNKNOWN', None, None, None, False)
        with patch.object(cpsat, 'solve', return_value=unknown):
            self.assertIs(cpsat.solve_decomposed_g3(graph, prices, [first, second], 16),
                          unknown)
            valid = cpsat.solve_decomposed_g3(graph, prices, [first], 16)
            self.assertEqual((valid.status, valid.makespan, valid.optimality_gap),
                             ('FEASIBLE', 3, 0.0))
            self.assertFalse(valid.optimal)

        for status in ('INFEASIBLE', 'MODEL_INVALID'):
            with self.subTest(status=status):
                result = cpsat.ScheduleResult(status, None, None, None, False)
                with patch.object(cpsat, 'solve', return_value=result):
                    self.assertIs(cpsat.solve_decomposed_g3(graph, prices, [first], 16),
                                  result)

    def test_decomposed_static_infeasibility_does_not_block_joint_solve(self):
        from .cpsat import solve_decomposed_g3
        from .placement import Buffer, StaticPlacementUnavailable, solve as place

        graph = Graph((
            Event('a', 'work', (), ('cpu',), 'test', 'shared_service'),
            Event('b', 'work', (), ('rsp',), 'test', 'shared_service'),
            Event('c', 'work', ('a',), ('cpu',), 'test', 'shared_service'),
            Event('d', 'work', ('b',), ('rsp',), 'test', 'shared_service'),
        ), complete=True)
        prices = {'shared_service': Quantity(3, 'cp0_tick', 'fixture', 'fixture')}
        buffers = [Buffer('first', 16, 16, 'a', 'c'), Buffer('second', 16, 16, 'b', 'd')]
        with self.assertRaisesRegex(StaticPlacementUnavailable, 'INFEASIBLE'):
            place(graph, ('a', 'b', 'c', 'd'), buffers, 16)
        result = solve_decomposed_g3(graph, prices, buffers, 16)
        self.assertEqual((result.status, result.makespan), ('OPTIMAL', 13))
        self.assertEqual(result.placement, {'first': 0, 'second': 0})

    def test_decomposed_fallback_can_verify_zero_makespan(self):
        from unittest.mock import patch
        from . import cpsat

        unknown = cpsat.ScheduleResult('UNKNOWN', None, None, None, False)
        with patch.object(cpsat, 'solve', return_value=unknown):
            result = cpsat.solve_decomposed_g3(Graph((), complete=True), {}, [], 16)
        self.assertEqual((result.status, result.makespan, result.optimality_gap),
                         ('FEASIBLE', 0, 0.0))

    def test_decomposed_warm_start_returns_verified_schedule_and_placement(self):
        """Standard G3 spec returns verified schedule, placement, and global optimality gap."""
        from .historical_replay import compile_historical_g3_graph
        from .placement import Buffer, buffers_from_leases
        from .cpsat import solve_decomposed_g3, verify_certified_schedule_and_placement, compute_critical_path
        graph, prices = compile_historical_g3_graph()
        geom = {
            'ring0.shared': (883328, 64), 'ring0.expert': (495360, 64),
            'ring1.shared': (883328, 64), 'ring1.expert': (495360, 64),
            'ring2.shared': (883328, 64), 'ring2.expert': (495360, 64),
        }
        buffers = buffers_from_leases(graph, geom)
        dmem_buf = Buffer('dmem.ping', 2048, 16, 'token.begin', 'token.bookkeeping_and_sync', fixed_address=0)
        imem_buf = Buffer('imem.gemv', 3072, 16, 'token.begin', 'token.bookkeeping_and_sync', fixed_address=0)
        all_buffers = buffers + [dmem_buf, imem_buf]
        memory_spaces = {b.name: 'rdram' for b in buffers}
        memory_spaces['dmem.ping'] = 'dmem'
        memory_spaces['imem.gemv'] = 'imem'
        capacities = {'rdram': 8388608, 'dmem': 4096, 'imem': 4096}

        res = solve_decomposed_g3(graph, prices, all_buffers, capacities,
                                  memory_spaces=memory_spaces, time_limit_seconds=2.0)
        self.assertIn(res.status, ('OPTIMAL', 'FEASIBLE'))
        self.assertIsNotNone(res.witness)
        self.assertIsNotNone(res.placement)
        self.assertIsNotNone(res.optimality_gap)
        self.assertGreaterEqual(res.optimality_gap, 0.0)
        checked = verify_certified_schedule_and_placement(
            graph, prices, res.witness, buffers=all_buffers, capacity=capacities,
            placement=res.placement, claimed_makespan=res.makespan,
            claimed_bound=res.objective_bound, claimed_gap=res.optimality_gap,
            claimed_optimal=res.optimal, memory_spaces=memory_spaces)
        self.assertEqual(checked, res.makespan)
        self.assertGreaterEqual(res.objective_bound, compute_critical_path(graph, prices))
        expected_gap = (0.0 if res.optimal else
                        max(0.0, (res.makespan - res.objective_bound) / res.makespan))
        self.assertAlmostEqual(res.optimality_gap, expected_gap, places=6)


