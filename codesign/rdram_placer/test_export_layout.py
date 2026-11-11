import copy
import json
import unittest
from pathlib import Path
from check_layout import check
from export_layout import generate
from optimize import InfeasiblePlacement

FIXTURE = Path(__file__).resolve().parents[1] / 'layout_v2_fixtures/good_l110.json'

class ExportTests(unittest.TestCase):
    def setUp(self):
        self.template = json.loads(FIXTURE.read_text())['layout']
        phases = self.template['phases']
        objects = []
        for r in self.template['regions']:
            if r['tier'] not in ('rdram','cart_rom'): continue
            lifetime = r['lifetime']
            objects.append(dict(id=r['id'], size_bytes=r['reserved_bytes'], alignment_bytes=r['alignment_bytes'],
                                live_phases=phases if lifetime['kind']=='static' else lifetime['phases'],
                                bytes_per_token=0, requests_per_token=0, access_evidence='STATIC',
                                fixed_tier=r['tier'], fixed_offset=r['offset_bytes']))
        self.spec = dict(phases=phases, capacities={'rdram': self.template['rdram_policy']['limit_bytes'],
                          'cart_rom':next(t['capacity_bytes'] for t in self.template['tiers'] if t['id']=='cart_rom')},
                         objects=objects)

    def test_fixture_fixed_layout_and_disabled_artifacts(self):
        result = generate(self.spec, self.template)
        self.assertEqual(check(result['layout'])['verdict'], 'PASS_PARTIAL')
        self.assertEqual(result['layout']['regions'], self.template['regions'])
        self.assertIn('ASSERT(0,', result['linker_fragment'])
        self.assertIn('#error', result['arena_header'])
        self.assertIn('T64_LOGITS_ADDR 0x80000000u', result['arena_header'])

    def test_smaller_cart_capacity_ignores_out_of_range_holes(self):
        spec = copy.deepcopy(self.spec)
        spec['capacities']['cart_rom'] = 3 * 1024 * 1024
        result = generate(spec, self.template)
        self.assertEqual(result['layout']['regions'], self.template['regions'])

    def test_export_inherits_cart_exclusions_from_template(self):
        # A formerly legal MILP placement in the SC64 USB reservation must
        # fail in the solver itself, not after an unusable map is emitted.
        spec = copy.deepcopy(self.spec)
        usb = next(r for t in self.template['tiers'] if t['id'] == 'cart_rom'
                   for r in t['excluded_ranges'] if r['id'] == 'usb')
        cart = min((o for o in spec['objects'] if o['fixed_tier'] == 'cart_rom'),
                   key=lambda o: o['size_bytes'])
        cart['fixed_offset'] = usb['offset_bytes']
        with self.assertRaises(InfeasiblePlacement):
            generate(spec, self.template)
        spec = copy.deepcopy(self.spec)
        spec['excluded_ranges'] = []  # cannot silently drop template holes
        with self.assertRaisesRegex(ValueError, 'excluded ranges'):
            generate(spec, self.template)

    def test_incomplete_or_mismatched_models_fail(self):
        spec = copy.deepcopy(self.spec); spec['objects'].pop()
        with self.assertRaises(ValueError): generate(spec, self.template)
        spec = copy.deepcopy(self.spec); spec['objects'][0]['size_bytes'] += 1
        with self.assertRaises(ValueError): generate(spec, self.template)
        spec = copy.deepcopy(self.spec); spec['objects'][0]['fixed_offset'] = self.spec['objects'][1]['fixed_offset']
        with self.assertRaises(ValueError): generate(spec, self.template)
        template = copy.deepcopy(self.template); template['coverage'] = 'source_bound'
        with self.assertRaises(ValueError): generate(self.spec, template)

if __name__ == '__main__': unittest.main()
