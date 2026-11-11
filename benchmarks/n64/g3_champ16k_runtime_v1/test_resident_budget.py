import unittest
from resident_budget import budget


class ResidentBudgetTest(unittest.TestCase):
    def setUp(self):
        self.ledger = {'elf_sha256': 'elf', 'unaccounted_bytes': 0,
                       'sampled_rdram_highwater_bytes': 7581464, 'total_bytes': 8388608}
        self.inputs = {'elf_sha256': 'elf'}
        self.result = {'passed': True}

    def test_sample_rejects_matrix_and_reports_deficit(self):
        value = budget(self.ledger, self.inputs, self.result, 'elf', 181632)
        self.assertEqual(value['sampled_headroom_bytes'], 16016)
        self.assertEqual(value['minimum_additional_bytes_to_free'], 165616)
        self.assertFalse(value['sample_can_fit'])
        self.assertTrue(budget(self.ledger, self.inputs, self.result, 'elf', 8192)['sample_can_fit'])

    def test_visitor_capture_is_bound_to_rom_and_sample(self):
        self.ledger['sampled_rdram_highwater_bytes'] = 7536368
        inputs = {'elf': 'elf', 'rom': 'rom'}
        result = {'passed': True, 'rom_sha256': 'rom', 'rdram_highwater': 7536368}
        value = budget(self.ledger, inputs, result, 'elf', 181632)
        self.assertEqual(value['sampled_headroom_bytes'], 61112)
        self.assertEqual(value['minimum_additional_bytes_to_free'], 120520)
        result['rom_sha256'] = 'other'
        with self.assertRaises(ValueError):
            budget(self.ledger, inputs, result, 'elf', 181632)
        result['rom_sha256'] = 'rom'
        result['rdram_highwater'] += 1
        with self.assertRaises(ValueError):
            budget(self.ledger, inputs, result, 'elf', 181632)

    def test_rejects_unbound_and_incomplete_inputs(self):
        with self.assertRaises(ValueError):
            budget(self.ledger, self.inputs, self.result, 'other', 1)
        self.ledger['unaccounted_bytes'] = 1
        with self.assertRaises(ValueError):
            budget(self.ledger, self.inputs, self.result, 'elf', 1)
        with self.assertRaises(ValueError):
            budget(self.ledger, self.inputs, {'passed': False}, 'elf', 1)


if __name__ == '__main__':
    unittest.main()
