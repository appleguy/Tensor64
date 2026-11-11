import math
import unittest
from compare_e3_extended import compare


def doc(n, panel='same'):
    return {'diagnostic_partial':False, 'panel_sha256':panel, 'per_prompt':[{'index':0,'bytes':1,'nll_nats':n*math.log(2)}]}


class ExtendedComparisonTest(unittest.TestCase):
    def test_paired_stats_and_control(self):
        seq = {s:{'p16':doc(10), 'c16':doc(10-(s-1995))} for s in range(1996,2004)}
        result = compare(seq, {'p16':doc(12), 'c16':doc(11)})
        self.assertAlmostEqual(result['mean_c16_minus_p16'], -4.5)
        self.assertAlmostEqual(result['sample_sd_c16_minus_p16'], math.sqrt(6))
        self.assertEqual(result['paired_sign_count'], {'negative':8,'zero':0,'positive':0})
        self.assertAlmostEqual(result['ce_only_c16_minus_p16_1996'], -1)
        self.assertAlmostEqual(result['seqkd_minus_ce_1996']['p16'], -2)
        self.assertAlmostEqual(result['seqkd_minus_ce_1996']['c16'], -2)
        self.assertIn('Exploratory', result['interval_note'])
        seq[2003]['c16'] = doc(1, 'different')
        with self.assertRaises(ValueError): compare(seq, {'p16':doc(12),'c16':doc(11)})

if __name__ == '__main__': unittest.main()
