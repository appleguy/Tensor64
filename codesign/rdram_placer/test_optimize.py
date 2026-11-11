import copy
import unittest
from optimize import solve, InfeasiblePlacement

class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.spec = {'phases':['decode','head'], 'capacities':{'rdram':128,'cart_rom':1024}, 'objects':[
            {'id':'pinned','size_bytes':64,'alignment_bytes':64,'live_phases':['decode','head'],'bytes_per_token':0,'requests_per_token':0,'access_evidence':'STATIC','pinned':True,'fixed_tier':'rdram','fixed_offset':0},
            {'id':'hot','size_bytes':64,'alignment_bytes':64,'live_phases':['decode'],'bytes_per_token':1000,'requests_per_token':2,'access_evidence':'ESTIMATED'},
            {'id':'cold','size_bytes':64,'alignment_bytes':64,'live_phases':['decode'],'bytes_per_token':100,'requests_per_token':1,'access_evidence':'ESTIMATED'},
            {'id':'overlay','size_bytes':64,'alignment_bytes':64,'live_phases':['head'],'bytes_per_token':1000,'requests_per_token':1,'access_evidence':'ESTIMATED'}]}
    def test_placement_and_alias(self):
        r=solve(self.spec); d={o['id']:o for o in r['placements']}
        self.assertEqual(d['pinned']['offset_bytes'], 0)
        self.assertEqual(d['hot']['tier'], 'rdram')
        self.assertEqual(d['cold']['tier'], 'cart_rom')
        self.assertEqual(d['overlay']['offset_bytes'], d['hot']['offset_bytes'])
        self.assertAlmostEqual(r['pi_ticks_per_token'], 57.967 + 2.407765*100)
        self.assertEqual(r, solve(self.spec))
    def test_fixed_overlap_rejected(self):
        self.spec['objects'][1].update(fixed_tier='rdram', fixed_offset=0)
        with self.assertRaises(ValueError): solve(self.spec)
    def test_cart_persistent(self):
        spec=copy.deepcopy(self.spec)
        for o in spec['objects'][1:]: o['fixed_tier']='cart_rom'
        r=solve(spec); cart=[o for o in r['placements'] if o['tier']=='cart_rom']
        self.assertEqual(len({o['offset_bytes'] for o in cart}),3)
    def test_bad_assumptions_rejected(self):
        self.spec['objects'][1]['access_evidence']='unknown'
        with self.assertRaises(ValueError): solve(self.spec)

    def test_excluded_ranges_pack_around_persistent_hole(self):
        def cart(name):
            return dict(id=name, size_bytes=64, alignment_bytes=64,
                        live_phases=['decode'], bytes_per_token=100,
                        requests_per_token=1, access_evidence='STATIC',
                        fixed_tier='cart_rom')
        spec = dict(phases=['decode'], capacities={'rdram':64, 'cart_rom':256},
                    objects=[cart('a'), cart('b')],
                    excluded_ranges=[dict(id='usb', tier='cart_rom',
                                          offset_bytes=64, size_bytes=64)])
        result = solve(spec)
        self.assertEqual({p['offset_bytes'] for p in result['placements']}, {0, 128})
        self.assertEqual(result, solve(spec))  # same input, same addresses
        self.assertGreater(result['pi_ms_per_token'], 0)

        fixed = copy.deepcopy(spec)
        fixed['objects'][0]['fixed_offset'] = 64
        with self.assertRaises(InfeasiblePlacement):
            solve(fixed)  # fixed allocation overlaps the USB reservation
        full = copy.deepcopy(spec)
        full['capacities']['cart_rom'] = 128
        with self.assertRaises(InfeasiblePlacement):
            solve(full)  # live footprint fits, but contiguous slots do not

    def test_excluded_ranges_validate_type_and_bounds(self):
        for excluded in ('bad', [dict(id='usb', tier='cart_rom',
                                     offset_bytes=1024, size_bytes=1)],
                         [dict(id='usb', tier='cart_rom',
                               offset_bytes=0, size_bytes=0)],
                         [dict(id='usb', tier='wrong',
                               offset_bytes=0, size_bytes=64)],
                         [dict(id='usb', tier='rdram',
                               offset_bytes=True, size_bytes=64)]):
            spec = copy.deepcopy(self.spec)
            spec['excluded_ranges'] = excluded
            with self.subTest(excluded=excluded), self.assertRaises(ValueError):
                solve(spec)

    def test_fixed_stack_above_policy_extent_and_alias_collision(self):
        def obj(name, addr, size):
            return dict(id=name, size_bytes=size, alignment_bytes=64, live_phases=['decode'],
                        bytes_per_token=0, requests_per_token=0, access_evidence='STATIC',
                        pinned=True, fixed_tier='rdram', fixed_offset=addr)
        spec = dict(phases=['decode'], capacities={'rdram':8388608,'cart_rom':1024},
                    rdram_policy_bytes=7597480, objects=[obj('code',0x80000000,64),
                                                         obj('stack',0x807f0000,65536)])
        result = solve(spec)
        self.assertEqual(result['placements'][1]['offset_bytes'], 0x7f0000)
        collision = copy.deepcopy(spec)
        collision['objects'].append(obj('alias',0xa0000000,64))
        with self.assertRaises(ValueError): solve(collision)
        spec['rdram_policy_bytes'] = 65536
        with self.assertRaises(ValueError): solve(spec)

    def test_critical_path_can_favor_smaller_unhidden_load(self):
        def asset(name, n):
            return dict(id=name, size_bytes=64, alignment_bytes=64, live_phases=['decode'],
                        bytes_per_token=n, requests_per_token=1, access_evidence='ESTIMATED')
        spec = {'phases':['decode'], 'capacities':{'rdram':64,'cart_rom':1024},
                'objects':[asset('large',1000), asset('late',100)]}
        self.assertEqual(solve(spec)['placements'][0]['tier'], 'rdram')
        spec['events'] = [
            dict(id='compute', resource='cpu', phase='decode', duration_ticks=5000),
            dict(id='load_large', resource='pi', phase='decode', duration_ticks=0, pi_object='large', bytes=1000, requests=1),
            dict(id='load_late', resource='pi', phase='decode', duration_ticks=0, pi_object='late', bytes=100, requests=1, after=['compute'])]
        result = solve(spec)
        self.assertEqual(result['placements'][1]['tier'], 'rdram')
        self.assertAlmostEqual(result['critical_path_ticks'], 5000)
        self.assertLessEqual(result['event_schedule'][1]['end_ticks'], result['event_schedule'][2]['start_ticks'])
        self.assertEqual(result, solve(spec))

    def test_pi_schedule_tracks_events_not_object_order(self):
        spec = self.stage_spec()
        # Reverse object order: output must follow events, preserve the slot
        # wait, and distinguish a skipped load from fixed event overhead.
        spec['objects'][1:] = reversed(spec['objects'][1:])
        spec['objects'][1]['fixed_tier'] = 'rdram'
        spec['capacities']['rdram'] = 128
        spec['events'][2]['duration_ticks'] = 10
        r = solve(spec)
        rows = r['pi_serial_schedule']
        self.assertEqual([row['id'] for row in rows], ['load_a', 'load_b'])
        self.assertEqual([row['object'] for row in rows], ['a', 'b'])
        self.assertEqual([row['bytes'] for row in rows], [64, 0])
        self.assertEqual(rows[1]['source_tier'], 'rdram')
        self.assertEqual(rows[1]['end_ticks'] - rows[1]['start_ticks'], 10)
        self.assertGreaterEqual(rows[1]['start_ticks'], r['event_schedule'][1]['end_ticks'])
        self.assertAlmostEqual(sum(row['ticks'] for row in rows), r['pi_ticks_per_token'])

    def test_schedule_requires_all_loads_and_acyclic_dependencies(self):
        spec = {'phases':['decode'], 'capacities':{'rdram':64,'cart_rom':1024},
                'objects':[dict(id='x', size_bytes=64, alignment_bytes=64, live_phases=['decode'],
                                bytes_per_token=100, requests_per_token=1, access_evidence='ESTIMATED')],
                'events':[dict(id='load',resource='pi',phase='decode',duration_ticks=0,
                               pi_object='x',bytes=99,requests=1)]}
        with self.assertRaises(ValueError): solve(spec)
        spec['events'][0]['bytes'] = 100
        spec['events'][0]['after'] = ['load']
        with self.assertRaises(ValueError): solve(spec)
        spec['events'][0]['after'] = []
        spec['events'][0]['resource'] = 'cpu'
        with self.assertRaises(ValueError): solve(spec)

    def stage_spec(self):
        def obj(name, **kwargs):
            d = dict(id=name, size_bytes=64, alignment_bytes=64, live_phases=['decode'],
                     bytes_per_token=0, requests_per_token=0, access_evidence='STATIC')
            d.update(kwargs)
            return d
        return {'phases':['decode'], 'capacities':{'rdram':64, 'cart_rom':1024},
                'objects':[obj('ring', pinned=True),
                           obj('a', fixed_tier='cart_rom', bytes_per_token=64, requests_per_token=1),
                           obj('b', fixed_tier='cart_rom', bytes_per_token=64, requests_per_token=1)],
                'events':[dict(id='load_a', resource='pi', phase='decode', duration_ticks=0, pi_object='a', bytes=64, requests=1, chunk_bytes=64),
                          dict(id='consume_a', resource='cpu', phase='decode', duration_ticks=1000, after=['load_a']),
                          dict(id='load_b', resource='pi', phase='decode', duration_ticks=0, pi_object='b', bytes=64, requests=1, chunk_bytes=64)],
                'stages':[dict(id='ring', object='ring', slot_count=1, slot_stride_bytes=64, slot_bytes=64)],
                'stage_holds':[dict(stage='ring',slot=0,acquire='load_a',release='consume_a'),
                               dict(stage='ring',slot=0,acquire='load_b',release='load_b')]}

    def test_stage_slot_waits_for_last_consumer(self):
        r = solve(self.stage_spec())
        e = {e['id']:e for e in r['event_schedule']}
        self.assertGreaterEqual(e['load_b']['start_ticks'], e['consume_a']['end_ticks'])
        self.assertGreater(e['load_b']['start_ticks'], e['load_a']['end_ticks'])

    def test_disjoint_phase_aliases_require_epoch_barrier(self):
        def obj(id, phase):
            return dict(id=id, size_bytes=64, alignment_bytes=64, live_phases=[phase],
                        bytes_per_token=0, requests_per_token=0, access_evidence='STATIC',
                        pinned=True, fixed_tier='rdram', fixed_offset=0)
        spec = dict(phases=['decode','head'], capacities={'rdram':64,'cart_rom':1024},
                    objects=[obj('a','decode'),obj('b','head')],
                    events=[dict(id='use_a', resource='cpu', phase='decode', duration_ticks=5000, uses=['a']),
                            dict(id='use_b', resource='rsp', phase='head', duration_ticks=2000, uses=['b'])])
        r = solve(spec)
        self.assertEqual([p['offset_bytes'] for p in r['placements']], [0, 0])
        self.assertEqual(r['event_schedule'][1]['start_ticks'], 5000)
        self.assertEqual(r['critical_path_ticks'], 7000)
        spec['events'][1]['uses'] = ['a']
        with self.assertRaises(ValueError): solve(spec)
        spec['events'][1]['uses'] = ['b']
        spec['events'].reverse()
        with self.assertRaises(ValueError): solve(spec)
        spec['events'].reverse()
        spec['phases'].append('head')
        with self.assertRaises(ValueError): solve(spec)

    def test_invalid_stage_schedules_fail_closed(self):
        spec = self.stage_spec(); spec['stage_holds'].pop()
        with self.assertRaises(ValueError): solve(spec)
        spec = self.stage_spec(); spec['events'][0]['chunk_bytes'] = 72
        with self.assertRaises(ValueError): solve(spec)
        spec = self.stage_spec(); spec['stage_holds'][0]['release'] = 'load_b'
        with self.assertRaises(ValueError): solve(spec)
        spec = self.stage_spec(); spec['objects'][0]['alignment_bytes'] = 8
        with self.assertRaises(ValueError): solve(spec)
        spec = self.stage_spec(); spec['stages'][0]['slot_count'] = 2
        with self.assertRaises(ValueError): solve(spec)
        spec = self.stage_spec(); del spec['events']
        with self.assertRaises(ValueError): solve(spec)

if __name__ == '__main__': unittest.main()
