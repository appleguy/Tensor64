import unittest

from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.placement import Buffer, solve, verify


def graph():
    return Graph(tuple(Event(str(i), 'fence', (str(i-1),) if i else (), (), 'test') for i in range(4)))


class PlacementTests(unittest.TestCase):
    def test_lifetime_and_independent_checker(self):
        g = graph(); order = ['0', '1', '2', '3']
        b = [Buffer('a', 8, 8, '0', '1'), Buffer('b', 8, 8, '2', '3')]
        p = solve(g, order, b, 8)
        self.assertEqual(p, {'a': 0, 'b': 0})
        with self.assertRaises(ValueError):
            verify(g, order, [b[0], Buffer('b', 8, 8, '1', '3')], 8, p)
        with self.assertRaises(ValueError):
            solve(g, order, [Buffer('code', 8, 8, '0', '3', code=True)], 8)

    def test_highs_placer_phase_lifetimes_and_alignment(self):
        from codesign.rdram_placer.optimize import solve as highs_solve
        g = graph(); order = ['0', '1', '2', '3']
        cases = [
            (80, [Buffer('fixed', 16, 16, '0', '3', fixed_address=0),
                  Buffer('early', 48, 16, '1', '1', True),
                  Buffer('late', 48, 16, '2', '2', True),
                  Buffer('shared', 32, 16, '1', '2', True)]),
            (96, [Buffer('fixed', 24, 8, '0', '3', fixed_address=0),
                  Buffer('aligned', 32, 32, '0', '2', True),
                  Buffer('overlap', 40, 8, '1', '3', True),
                  Buffer('after', 24, 8, '3', '3', True)]),
        ]
        for capacity, buffers in cases:
            with self.subTest(capacity=capacity):
                cp = solve(g, order, buffers, capacity)
                objs = []
                for b in buffers:
                    o = dict(id=b.name, size_bytes=b.size, alignment_bytes=b.align,
                             live_phases=order[int(b.birth):int(b.last_use)+1],
                             bytes_per_token=b.size if b.movable else 0,
                             requests_per_token=0, access_evidence='STATIC')
                    if not b.movable:
                        o.update(pinned=True, fixed_tier='rdram')
                    if b.fixed_address is not None:
                        o['fixed_offset'] = b.fixed_address
                    objs.append(o)
                result = highs_solve(dict(phases=order, capacities={'rdram': capacity, 'cart_rom': 1024},
                                          objects=objs))
                by_id = {p['id']: p for p in result['placements']}
                highs_cart_bytes = sum(b.size for b in buffers if by_id[b.name]['tier'] != 'rdram')
                self.assertEqual(verify(g, order, buffers, capacity, cp), highs_cart_bytes)

    def test_highs_static_optimum(self):
        import highspy
        g = graph(); order = ['0', '1', '2', '3']
        # All objects live together; capacity is exactly a knapsack constraint.
        b = [Buffer('a', 6, 1, '0', '3', True), Buffer('b', 4, 1, '0', '3', True), Buffer('c', 3, 1, '0', '3', True)]
        p = solve(g, order, b, 8)
        h = highspy.Highs(); h.setOptionValue('output_flag', False)
        x = [h.addBinary() for _ in b]
        h.addConstr(sum(o.size * v for o, v in zip(b, x)) <= 8)
        h.maximize(sum(o.size * v for o, v in zip(b, x)))
        self.assertEqual(sum(o.size for o in b) - verify(g, order, b, 8, p), round(h.getObjectiveValue()))


class IntegrationTests(unittest.TestCase):
    def test_lease_binding_and_actual_ledger_when_available(self):
        import json
        import os
        from codesign.tick_e2e.event_ir import Lease
        from codesign.tick_e2e.placement import buffers_from_leases, visitor_static_buffers
        g0 = graph()
        g = Graph(g0.events, (Lease('ring', 0, '0', '1'), Lease('ring', 1, '2', '3')))
        buffers = buffers_from_leases(g, {'ring': (8, 8)})
        p = solve(g, ['0', '1', '2', '3'], buffers, 8)
        self.assertEqual(list(p.values()), [0, 0])
        path = os.environ.get('T64_VISITOR_LEDGER')
        if path:
            with open(path) as f:
                ledger = json.load(f)
            static, heap = visitor_static_buffers(ledger, '0', '3')
            result = solve(g, ['0', '1', '2', '3'], static, ledger['total_bytes'])
            self.assertEqual(verify(g, ['0', '1', '2', '3'], static, ledger['total_bytes'], result), 0)
            self.assertEqual(sum(x.size for x in static) + heap['size_bytes'], ledger['total_bytes'])
            self.assertGreater(heap['sampled_used_bytes'], 0)

    def test_residency_alternative_is_explicit_and_unpriced(self):
        from codesign.tick_e2e.placement import attach_residency_alternative, residency_choices
        from codesign.tick_e2e.service_catalog import price_graph
        g = attach_residency_alternative(graph(), name='weights', consumer='2', size=32, source='asset')
        events = {e.id: e for e in g.events}
        self.assertEqual(events['placement.weights.cart'].size.value, 32)
        self.assertIn('placement.weights.cart', events['2'].prerequisites)
        self.assertIn('placement.weights.resident', events['2'].prerequisites)
        self.assertTrue(any(x['event_id'] == 'placement.weights.cart' for x in price_graph(g).unpriced))
        from codesign.tick_e2e.placement import verify_residency_choices
        buffers = [Buffer('weights', 32, 1, '0', '3', True)]
        choices = residency_choices(buffers, {'weights': None})
        self.assertEqual(choices, {'placement.weights': 'cart'})
        verify_residency_choices(g, buffers, {'weights': None}, choices)
        from dataclasses import replace
        disconnected = Graph(tuple(replace(e, prerequisites=tuple(d for d in e.prerequisites
                             if not d.startswith('placement.weights.'))) if e.id == '2' else e
                             for e in g.events), omissions=g.omissions)
        with self.assertRaisesRegex(ValueError, 'common consumer'):
            verify_residency_choices(disconnected, buffers, {'weights': None}, choices)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            verify_residency_choices(g, buffers, {'weights': None}, {'placement.weights': 'resident'})
        with self.assertRaisesRegex(ValueError, 'invalid graph'):
            verify_residency_choices(g, [Buffer('weights', 16, 1, '0', '3', True)], {'weights': None}, choices)

    def test_g3_reference_static_ledger(self):
        import json
        import os
        from graphlib import TopologicalSorter
        from codesign.tick_e2e.g3_recipe import compile_g3_reference
        from codesign.tick_e2e.placement import buffers_from_leases, visitor_static_buffers
        path = os.environ.get('T64_VISITOR_LEDGER')
        if not path:
            self.skipTest('set T64_VISITOR_LEDGER to regenerated visitor ledger')
        g = compile_g3_reference()
        order = tuple(TopologicalSorter({e.id: e.prerequisites for e in g.events}).static_order())
        with open(path) as f:
            ledger = json.load(f)
        static, heap = visitor_static_buffers(ledger, order[0], order[-1])
        witness = solve(g, order, static, ledger['total_bytes'])
        self.assertEqual(verify(g, order, static, ledger['total_bytes'], witness), 0)
        self.assertEqual(sum(b.size for b in static) + heap['size_bytes'], ledger['total_bytes'])
        first = g.leases[0]
        event = next(e for e in g.events if e.id == first.acquire)
        self.assertIsNotNone(event.size)
        ring = buffers_from_leases(g, {first.region: (event.size.value, 1)})
        self.assertTrue(ring)
        self.assertEqual(ring[0].birth, first.acquire)
        self.assertEqual(ring[0].last_use, first.release)
        ring_witness = solve(g, order, ring, event.size.value)
        self.assertEqual(len(set(ring_witness.values())), 1)
        self.assertEqual(verify(g, order, ring, event.size.value, ring_witness), 0)

    def test_generations_share_storage_address(self):
        from codesign.tick_e2e.event_ir import Lease
        from codesign.tick_e2e.placement import buffers_from_leases
        g = Graph(graph().events, (Lease('ring', 0, '0', '1'), Lease('ring', 1, '2', '3')))
        order = ['0', '1', '2', '3']
        b = buffers_from_leases(g, {'ring': (8, 8)})
        witness = solve(g, order, b, 16)
        from dataclasses import replace
        with self.assertRaisesRegex(ValueError, 'does not match graph lease'):
            solve(g, order, [replace(b[0], last_use='0'), b[1]], 16)
        with self.assertRaisesRegex(ValueError, 'missing graph lease buffer'):
            solve(g, order, b[:1], 16)
        self.assertEqual(witness['ring@0'], witness['ring@1'])
        with self.assertRaisesRegex(ValueError, 'storage address changes'):
            verify(g, order, b, 16, {'ring@0': 0, 'ring@1': 8})
        # Without a stable address, the two generations could evade the two
        # fixed claims, but no single physical ring address is feasible.
        b += [Buffer('left', 8, 8, '0', '1', fixed_address=0),
              Buffer('right', 8, 8, '2', '3', fixed_address=8)]
        with self.assertRaisesRegex(ValueError, 'not proven optimal'):
            solve(g, order, b, 16)

    def test_alternative_cannot_mark_unmodelled_fetch_complete(self):
        from codesign.tick_e2e.placement import attach_residency_alternative
        from codesign.tick_e2e.event_ir import IncompleteGraphError
        g = Graph(graph().events, complete=True)
        g = attach_residency_alternative(g, name='x', consumer='2', size=4, source='test')
        self.assertFalse(g.complete)
        self.assertTrue(any('destination lease unresolved' in x for x in g.omissions))
        from codesign.tick_e2e.replay import replay
        with self.assertRaises(IncompleteGraphError):
            replay(g, {})

    def test_reserve_opaque_visitor_heap(self):
        import json, os
        from codesign.tick_e2e.placement import visitor_static_buffers
        path = os.environ.get('T64_VISITOR_LEDGER')
        if not path:
            self.skipTest('set T64_VISITOR_LEDGER to regenerated visitor ledger')
        with open(path) as f:
            ledger = json.load(f)
        g = graph(); order = ['0', '1', '2', '3']
        buffers, heap = visitor_static_buffers(ledger, '0', '3', reserve_heap=True)
        self.assertEqual(sum(b.size for b in buffers), ledger['total_bytes'])
        self.assertEqual(next(b.size for b in buffers if b.name == 'ledger.opaque_heap'), heap['size_bytes'])
        solve(g, order, buffers, ledger['total_bytes'])
        with self.assertRaisesRegex(ValueError, 'not proven optimal'):
            solve(g, order, buffers + [Buffer('unknown_arena', 1, 1, '0', '3')], ledger['total_bytes'])

    def test_timed_schedule_must_respect_aliased_leases(self):
        from codesign.tick_e2e.inventory import Quantity
        from codesign.tick_e2e.placement import verify_timed_placement
        from codesign.tick_e2e.verify_schedule import Interval
        # Two independent pipelines have a safe chosen topological order, but
        # dependency-valid schedules may overlap their lifetimes in real time.
        g = Graph((Event('a0', 'load', (), ('pi',), 'test', 'a0'),
                   Event('a1', 'use', ('a0',), ('cpu',), 'test', 'a1'),
                   Event('b0', 'load', (), ('sp_dma',), 'test', 'b0'),
                   Event('b1', 'use', ('b0',), ('rsp',), 'test', 'b1')), complete=True)
        order = ['a0', 'a1', 'b0', 'b1']
        b = [Buffer('a', 8, 8, 'a0', 'a1'), Buffer('b', 8, 8, 'b0', 'b1')]
        p = solve(g, order, b, 8)
        prices = {e.id: Quantity(2, 'cp0_tick', 'STATIC', 'test') for e in g.events}
        concurrent = {'a0': Interval(0, 2), 'a1': Interval(2, 4),
                      'b0': Interval(0, 2), 'b1': Interval(2, 4)}
        with self.assertRaisesRegex(ValueError, 'timed live address alias'):
            verify_timed_placement(g, prices, concurrent, order, b, 8, p)
        serial = dict(concurrent, b0=Interval(4, 6), b1=Interval(6, 8))
        self.assertEqual(verify_timed_placement(g, prices, serial, order, b, 8, p), 8)
        serial['b1'] = Interval(5, 7)
        with self.assertRaisesRegex(ValueError, 'dependency violation'):
            verify_timed_placement(g, prices, serial, order, b, 8, p)

    def test_real_linked_code_requires_matching_elf_map_and_address(self):
        import hashlib, os
        from pathlib import Path
        from codesign.tick_e2e.placement import linked_code_buffer
        root = os.environ.get('T64_VISITOR_BUILD')
        if not root:
            self.skipTest('set T64_VISITOR_BUILD to captured visitor build')
        obj = Path(root) / 'build/obj'
        elf, mp = obj / 'e2e_decoder_v1.elf', obj / 'e2e_decoder_v1.map'
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        args = dict(elf=elf, map_file=mp, elf_sha256=sha(elf), map_sha256=sha(mp),
                    tool_prefix='/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-',
                    symbol='demo_token_bytes', expected_address=0x80027040, birth='0', last_use='3')
        code = linked_code_buffer(**args)
        self.assertTrue(code.code)
        g = graph(); p = solve(g, ['0', '1', '2', '3'], [code], 8388608)
        self.assertEqual(p[code.name], code.fixed_address)
        from codesign.tick_e2e.placement import verify_icache_pairs
        safe = linked_code_buffer(**dict(args, symbol='visitor_encode_ascii', expected_address=0x800270a0))
        conflict = linked_code_buffer(**dict(args, symbol='t64_mat_get_code', expected_address=0x8001f000))
        code_buffers = [code, safe, conflict]
        code_placement = solve(g, ['0', '1', '2', '3'], code_buffers, 8388608)
        verify_icache_pairs(g, ['0', '1', '2', '3'], code_buffers, 8388608, code_placement,
                            [(code.name, safe.name)])
        with self.assertRaisesRegex(ValueError, 'I-cache index conflict'):
            verify_icache_pairs(g, ['0', '1', '2', '3'], code_buffers, 8388608, code_placement,
                                [(code.name, conflict.name)])
        from dataclasses import replace
        for altered in (replace(code, fixed_address=code.fixed_address + 32),
                        replace(code, size=code.size - 1),
                        replace(code, code_evidence=None)):
            with self.assertRaises(ValueError):
                solve(g, ['0', '1', '2', '3'], [altered], 8388608)
        with self.assertRaisesRegex(ValueError, 'checked linker layout'):
            solve(g, ['0', '1', '2', '3'],
                  [Buffer('code.fake', 4, 1, '0', '3', fixed_address=0, code=True)], 8388608)
        with self.assertRaisesRegex(ValueError, 'expected RDRAM location'):
            linked_code_buffer(**dict(args, expected_address=args['expected_address'] + 32))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            linked_code_buffer(**dict(args, map_sha256='0' * 64))
        with self.assertRaisesRegex(ValueError, 'missing or ambiguous'):
            linked_code_buffer(**dict(args, symbol='definitely_missing'))

    def test_real_visitor_move_bindings(self):
        import json, os
        from codesign.tick_e2e.g3_recipe import compile_g3_reference
        from codesign.tick_e2e.visitor import attach_visitor
        from codesign.tick_e2e.placement import visitor_move_bindings
        path = os.environ.get('T64_VISITOR_LEDGER')
        if not path:
            self.skipTest('set T64_VISITOR_LEDGER to regenerated visitor ledger')
        with open(path) as f:
            ledger = json.load(f)
        g = attach_visitor(compile_g3_reference(), encode_prompt=True, eos=False, redraw=False)
        bindings = {b['ledger_row']: b for b in visitor_move_bindings(g, ledger)}
        if ledger.get('ledger_version') == 'visitor-v2':
            # v2 also counts diagnostic rows outside the tokenizer/MOVE mapping.
            bound_bytes = sum(r['size_bytes'] for r in ledger['rows'] if r['name'] in bindings)
        else:
            bound_bytes = ledger['move_candidate_bytes']
        self.assertEqual(sum(b['legacy_bytes'] for b in bindings.values()), bound_bytes)
        self.assertEqual(bindings['.rodata.demo_merges']['events'], ('visitor.prompt_encode',))
        self.assertIn('cart.block[512]', bindings['.rodata.demo_merges']['staging'])
        self.assertEqual(bindings['.rodata.demo_merges']['static_symbols'], ('bounce', 'cart'))
        self.assertEqual(bindings['.rodata.demo_token_pool']['events'], ('visitor.prompt_encode', 'visitor.piece_lookup'))
        self.assertIn('piece[128]', bindings['.rodata.demo_token_pool']['staging'])
        self.assertEqual(bindings['.rodata.demo_token_pool']['static_symbols'], ('bounce', 'cart', 'piece'))
        self.assertIsNone(bindings['.rodata.demo_token_pool']['transfer_bytes'])
        self.assertEqual(bindings['.bss.hw_log']['transfer_bytes'], 0)

    def test_tracked_visitor_v2_partitions(self):
        import json
        from pathlib import Path
        from codesign.rdram_placer.check_ledger import BASE, check_ledger
        from codesign.tick_e2e.placement import (bind_ledger_data_buffers, visitor_move_bindings,
                                                  visitor_static_buffers)

        fixtures = Path(__file__).resolve().parents[1] / 'rdram_placer/visitor_layout_v2'
        for variant in ('baseline', 'solved'):
            with self.subTest(variant=variant):
                ledger = json.loads((fixtures / f'{variant}_ledger_v2.json').read_text())
                static, heap = visitor_static_buffers(ledger, '0', '3')
                expected = [(r['start'] - BASE, r['size_bytes']) for r in ledger['rows']
                            if r['name'] != 'HEAP']
                self.assertEqual([(b.fixed_address, b.size) for b in static], expected)
                self.assertTrue(all(not b.movable and b.storage is None for b in static))
                self.assertEqual(sum(b.size for b in static) + heap['size_bytes'], ledger['total_bytes'])
                reserved, _ = visitor_static_buffers(ledger, '0', '3', reserve_heap=True)
                self.assertEqual(sum(b.size for b in reserved), ledger['total_bytes'])
                self.assertEqual(bind_ledger_data_buffers(ledger, reserved, []), reserved)
                if variant == 'baseline':
                    bindings = visitor_move_bindings(graph(), ledger)
                    self.assertEqual(len(bindings), 5)
                    self.assertTrue(all(b['transfer_bytes'] is None for b in bindings[:4]))
                else:
                    with self.assertRaisesRegex(ValueError, 'inventory incomplete'):
                        visitor_move_bindings(graph(), ledger)
                    host_fixture = dict(ledger, candidate_layout_scope={
                        'evidence_class': 'HOST_FIXTURE_ONLY',
                        'slot': ledger['tokenizer_cart_asset'],
                    })
                    self.assertEqual(check_ledger(host_fixture)['verdict'], 'PASS_LEDGER_V2_LIMITED')
                    with self.assertRaisesRegex(ValueError, 'invalid visitor ledger partition'):
                        visitor_static_buffers(host_fixture, '0', '3')

                with self.assertRaisesRegex(ValueError, 'invalid visitor ledger partition'):
                    visitor_static_buffers(dict(ledger, move_candidate_bytes=0), '0', '3')

    def test_cart_fetch_writes_bound_staging_lease(self):
        from dataclasses import replace
        from graphlib import TopologicalSorter
        from codesign.tick_e2e.event_ir import Lease
        from codesign.tick_e2e.placement import (attach_residency_alternative,
            buffers_from_leases, residency_choices, verify_residency_choices, verify_placement_alternatives)
        events = list(graph().events)
        events[2] = replace(events[2], reads=('ring@0',))
        g = Graph(tuple(events), (Lease('ring', 0, '0', '3'),))
        stage = buffers_from_leases(g, {'ring': (8, 8)})[0]
        g = attach_residency_alternative(g, name='asset', consumer='2', size=8,
                                         source='test', staging=stage)
        event = next(e for e in g.events if e.id == 'placement.asset.cart')
        self.assertEqual(event.writes, ('ring@0',))
        order = tuple(TopologicalSorter({e.id: e.prerequisites for e in g.events}).static_order())
        buffers = [stage, Buffer('asset', 8, 8, '0', '3', movable=True)]
        witness = solve(g, order, buffers, 8)
        choices = residency_choices(buffers, witness)
        self.assertEqual(choices, {'placement.asset': 'cart'})
        verify_residency_choices(g, buffers, witness, choices)
        self.assertEqual(verify_placement_alternatives(g, order, buffers, 8, witness, choices), 8)
        with self.assertRaisesRegex(ValueError, 'invalid address'):
            verify_placement_alternatives(g, order, buffers, 8,
                                          dict(witness, **{'ring@0': 8}), choices)
        with self.assertRaisesRegex(ValueError, 'invalid or unconsumed'):
            attach_residency_alternative(Graph(tuple(events), (Lease('ring', 0, '0', '3'),)),
                                         name='asset', consumer='2', size=9,
                                         source='test', staging=stage)
        self.assertFalse(g.complete)

    def test_cart_visitor_static_staging_symbols(self):
        import hashlib, os
        from dataclasses import replace
        from graphlib import TopologicalSorter
        from pathlib import Path
        from codesign.tick_e2e.g3_recipe import compile_g3_reference
        from codesign.tick_e2e.visitor import attach_visitor
        from codesign.tick_e2e.placement import linked_data_buffer
        root = os.environ.get('T64_CART_VISITOR_BUILD')
        if not root:
            self.skipTest('set T64_CART_VISITOR_BUILD to captured cart visitor build')
        obj = Path(root) / 'build/obj'
        elf, mp = obj / 'e2e_decoder_v1.elf', obj / 'e2e_decoder_v1.map'
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        g = attach_visitor(compile_g3_reference(), encode_prompt=True, eos=False, redraw=False)
        order = tuple(TopologicalSorter({e.id: e.prerequisites for e in g.events}).static_order())
        args = dict(elf=elf, map_file=mp, elf_sha256=sha(elf), map_sha256=sha(mp),
                    tool_prefix='/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-',
                    map_source='obj/visitor_cart_pi.o', birth=order[0], last_use=order[-1])
        b = [linked_data_buffer(**args, symbol=symbol, alignment=align)
             for symbol, align in (('bounce', 64), ('piece', 1), ('cart', 1))]
        self.assertEqual({x.name: x.size for x in b},
                         {'data.bounce': 512, 'data.piece': 128, 'data.cart': 564})
        placement = solve(g, order, b, 8388608)
        self.assertEqual(verify(g, order, b, 8388608, placement), 0)
        with self.assertRaisesRegex(ValueError, 'differs from checked linker layout'):
            solve(g, order, [replace(b[0], fixed_address=b[0].fixed_address + 64)], 8388608)
        with self.assertRaisesRegex(ValueError, 'expected source'):
            linked_data_buffer(**dict(args, map_source='wrong.o'), symbol='bounce', alignment=64)
        ledger_path = os.environ.get('T64_CART_VISITOR_LEDGER')
        if ledger_path:
            import json
            from codesign.tick_e2e.placement import bind_ledger_data_buffers, visitor_static_buffers
            with open(ledger_path) as f:
                ledger = json.load(f)
            static, heap = visitor_static_buffers(ledger, order[0], order[-1], reserve_heap=True)
            static = bind_ledger_data_buffers(ledger, static,
                        [('.bss.' + item.data_evidence.symbol, item) for item in b])
            self.assertEqual(sum(item.size for item in static), ledger['total_bytes'])
            self.assertEqual(heap['size_bytes'], 6944424)
            full = solve(g, order, static, ledger['total_bytes'])
            self.assertEqual(verify(g, order, static, ledger['total_bytes'], full), 0)
            with self.assertRaisesRegex(ValueError, 'does not exactly match'):
                bind_ledger_data_buffers(ledger, static, [('.bss.bounce', b[0])])

    def test_cart_piece_expansion_matches_physical_trace_geometry(self):
        from dataclasses import replace

        import json, os, re
        from graphlib import TopologicalSorter
        from pathlib import Path
        from codesign.tick_e2e.g3_recipe import compile_g3_reference
        from codesign.tick_e2e.visitor import attach_visitor
        from codesign.tick_e2e.visitor_piece import piece_transfers, expand_piece, piece_from_capture
        from codesign.tick_e2e.placement import buffers_from_leases, linked_data_buffer, bind_linked_data_to_lease
        build = os.environ.get('T64_CART_VISITOR_BUILD')
        trace = os.environ.get('T64_CART_VISITOR_TRACE')
        if not build or not trace:
            self.skipTest('set cart visitor build and trace')
        root = Path(build)
        identity = json.loads((root / 'build_identity.json').read_text())
        asset = (root / 'build/obj/fsroot/visitor_tok.bin').read_bytes()
        layout = identity['cart_layout']['visitor_tok.bin']
        lines = re.findall(r'VISITOR,TOK_DECODE,id=(\d+),bytes=(\d+),pi_ticks=\d+,pi_reads=(\d+),pi_bytes=(\d+),wall_ticks=\d+,ticks_per_sec=\d+,hex=([0-9a-f]*)', Path(trace).read_text())
        self.assertTrue(lines)
        for token, length, reads, nbytes, raw in lines:
            piece, transfers = piece_transfers(asset, identity['cart_tokenizer_sha256'], layout['rom_offset'], int(token))
            self.assertEqual(piece.hex(), raw)
            self.assertEqual(len(piece), int(length))
            self.assertEqual(len(transfers), int(reads))
            self.assertEqual(sum(t['dma_bytes'] for t in transfers), int(nbytes))
        record = piece_from_capture(root, Path(trace).parent, len(lines)-1)
        self.assertEqual(record['token_id'], int(token))
        self.assertEqual(record['transfers'], transfers)
        self.assertTrue(record['synthetic_untrained'])
        with self.assertRaisesRegex(ValueError, 'inconsistent physical token trace'):
            piece_from_capture(root, Path(trace).parent, len(lines))
        g = attach_visitor(compile_g3_reference(), encode_prompt=False, eos=False, redraw=False)
        oversized = record['transfers'] + tuple(t for t in record['transfers'] if t['kind'] == 'piece') * 128
        with self.assertRaisesRegex(ValueError, 'destination capacity'):
            expand_piece(g, oversized)
        g = expand_piece(g, record['transfers'])
        self.assertFalse(g.complete)
        events = {e.id: e for e in g.events}
        self.assertIn('visitor.piece_dma.output@0', events['visitor.sanitize_piece'].reads)
        for i, transfer in enumerate(record['transfers']):
            self.assertEqual('visitor.piece_dma.output@0' in events[f'visitor.piece_dma.{i}.copy'].writes,
                             transfer['kind'] == 'piece')
        from codesign.tick_e2e.service_catalog import price_graph
        pricing = price_graph(g)
        unpriced = {x['event_id'] for x in pricing.unpriced}
        self.assertTrue(all(e.id in unpriced for e in g.events if e.operation == 'cart_piece_pi'))
        order = tuple(TopologicalSorter({e.id: e.prerequisites for e in g.events}).static_order())
        stage = buffers_from_leases(g, {'visitor.piece_dma.bounce': (512, 64),
                                        'visitor.piece_dma.output': (128, 1)})
        import hashlib
        obj = root / 'build/obj'
        elf, mp = obj / 'e2e_decoder_v1.elf', obj / 'e2e_decoder_v1.map'
        linked = linked_data_buffer(elf=elf, map_file=mp,
                   elf_sha256=identity['elf_sha256'], map_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
                   tool_prefix='/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-',
                   symbol='bounce', map_source='obj/visitor_cart_pi.o', alignment=64,
                   birth=stage[0].birth, last_use=stage[0].last_use)
        output = linked_data_buffer(elf=elf, map_file=mp,
                   elf_sha256=identity['elf_sha256'], map_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
                   tool_prefix='/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-',
                   symbol='piece', map_source='obj/visitor_cart_pi.o', alignment=1,
                   birth=stage[1].birth, last_use=stage[1].last_use)
        stage = [bind_linked_data_to_lease(stage[0], linked), bind_linked_data_to_lease(stage[1], output)]
        p = solve(g, order, stage, 8388608)
        self.assertEqual(p[stage[0].name], linked.fixed_address)
        self.assertEqual(verify(g, order, stage, 8388608, p), 0)
        ledger_path = os.environ.get('T64_CART_VISITOR_LEDGER')
        if ledger_path:
            from codesign.tick_e2e.placement import (visitor_static_buffers, bind_ledger_data_buffers,
                                                      verify_static_subleases)
            with open(ledger_path) as f:
                ledger = json.load(f)
            static, heap = visitor_static_buffers(ledger, order[0], order[-1], reserve_heap=True)
            permanent = linked_data_buffer(elf=elf, map_file=mp,
                       elf_sha256=identity['elf_sha256'], map_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
                       tool_prefix='/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-',
                       symbol='bounce', map_source='obj/visitor_cart_pi.o', alignment=64,
                       birth=order[0], last_use=order[-1])
            permanent_output = replace(output, birth=order[0], last_use=order[-1])
            static = bind_ledger_data_buffers(ledger, static, [('.bss.bounce', permanent),
                                                                 ('.bss.piece', permanent_output)])
            full = solve(g, order, static, ledger['total_bytes'])
            bindings = {'visitor.piece_dma.bounce': ('data.bounce', 0, 512, 64),
                        'visitor.piece_dma.output': ('data.piece', 0, 128, 1)}
            verify_static_subleases(g, order, static, ledger['total_bytes'], full, bindings)
            with self.assertRaisesRegex(ValueError, 'geometry'):
                verify_static_subleases(g, order, static, ledger['total_bytes'], full,
                    {'visitor.piece_dma.bounce': ('data.bounce', 64, 512, 64)})
            with self.assertRaisesRegex(ValueError, 'too small'):
                verify_static_subleases(g, order, static, ledger['total_bytes'], full,
                    {'visitor.piece_dma.bounce': ('data.bounce', 0, 1, 64)})
            self.assertEqual(heap['size_bytes'], 6944424)
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            piece_transfers(asset, '0' * 64, layout['rom_offset'], int(token))


if __name__ == '__main__': unittest.main()
