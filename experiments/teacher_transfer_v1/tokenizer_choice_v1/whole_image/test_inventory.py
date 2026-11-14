import copy
import unittest
from pathlib import Path
from inventory import BASE, LIMIT, inventory, validate


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.s = [dict(id='a', offset=0, size=16, alignment=8),
                  dict(id='b', offset=16, size=16, alignment=8)]
        self.required = ['a', 'b']

    def test_partition_failures(self):
        validate(self.s, self.required, 32, 32)
        for field, val in [('offset', 8), ('offset', 17), ('size', 17), ('alignment', 32)]:
            x = copy.deepcopy(self.s); x[1][field] = val
            with self.assertRaises(ValueError): validate(x, self.required, 32, 32)
        with self.assertRaises(ValueError): validate(self.s[:1], self.required, 32, 32)
        with self.assertRaises(ValueError): validate(self.s, self.required, 32, 31)

    @unittest.skipUnless((BASE / 'build-phys/g5l2/manifest.json').exists(), 'private pinned fixture unavailable')
    def test_pinned_image(self):
        b = BASE / 'build-phys/g5l2'
        x = inventory(b / 'x5v6_g5l2.z64', b / 'manifest.json')
        self.assertEqual(x['rom_bytes'], 66715648)
        self.assertEqual(x['measured_rdram_highwater_bytes'], 7579584)
        self.assertEqual(x['external_sd_bank']['bytes'], 429504512)
        self.assertEqual([r['solver_status'] for r in x['candidate_relaxed_lower_bounds']], ['INFEASIBLE_SUM_BOUND', 'INFEASIBLE_SUM_BOUND'])
        self.assertEqual([r['minimum_asset_bytes'] for r in x['candidate_relaxed_lower_bounds']], [67217556, 69974164])
        self.assertEqual(sum(s['size'] for s in x['sections']), x['rom_bytes'])
        self.assertEqual(next(s['size'] for s in x['sections'] if s['id'] == 'g3_rows.bin'), 4456448)


if __name__ == '__main__': unittest.main()
