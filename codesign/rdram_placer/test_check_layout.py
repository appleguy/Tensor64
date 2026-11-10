import copy
import json
import unittest
from pathlib import Path
from check_layout import check

FIXTURES = Path(__file__).resolve().parents[1] / 'layout_v2_fixtures'

class LayoutTests(unittest.TestCase):
    def test_fixtures(self):
        for p in sorted(FIXTURES.glob('*.json')):
            with self.subTest(p=p.name):
                f = json.loads(p.read_text())
                result = check(f['layout'])
                self.assertEqual({e['code'] for e in result['errors']}, set(f['expected']['errors']))
                if 'rdram_high_water_bytes' in f['expected'] and 'tiers' in result:
                    self.assertEqual(result['tiers']['rdram']['peak_bytes'], f['expected']['rdram_high_water_bytes'])

    def test_alias_and_lifetime(self):
        f = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        r = copy.deepcopy(f['regions'][0]); r['id'] = 'alias'; r['offset_bytes'] += 0xa0000000
        f['regions'].append(r)
        self.assertIn('E_LIVE_OVERLAP', {e['code'] for e in check(f)['errors']})

if __name__ == '__main__': unittest.main()
