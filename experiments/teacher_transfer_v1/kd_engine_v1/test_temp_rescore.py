import math
import unittest
from temp_rescore import rescore, token_logp


def head(logits, obs_index, vocab_tail_mass=0.0):
    z = math.log(sum(math.exp(x) for x in logits) / (1 - vocab_tail_mass))
    return {'logZ': z, 'observed_logp': logits[obs_index] - z, 'captured_mass': 1 - vocab_tail_mass,
            'top128': [{'logit': x} for x in logits]}


class Temp(unittest.TestCase):
    def test_t1_reproduces_stored_logp(self):
        h = head([3.0, 2.0, 1.0] + [0.0] * 125, 1, vocab_tail_mass=0.01)
        self.assertAlmostEqual(token_logp(h, 1.0, 1000), h['observed_logp'], places=9)

    def test_sharp_wrong_prefers_higher_T(self):
        # teacher puts the mass on token 0 but reference is token 1: raising T helps
        w = [{'heads': [head([10.0, 6.0] + [0.0] * 126, 1)] * 4}] * 2
        panel = [{'answer': 'abcd', 'fold': 'fit'}, {'answer': 'abcd', 'fold': 'report'}]
        r = rescore(w, panel, 128)
        self.assertGreater(r['T_star'], 1.0)
        self.assertLess(r['report_bpb_Tstar'], r['report_bpb_T1'])


if __name__ == '__main__':
    unittest.main()
