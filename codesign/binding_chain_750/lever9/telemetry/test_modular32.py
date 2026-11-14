import unittest
import modular32 as m
import experimental_log


class Modular32(unittest.TestCase):
    def bound(self, samples, upper):
        return m.check(samples, duration_ns=upper, frequency_num=1_000_000_000,
                       frequency_den=1, uncertainty_ns=0)

    def test_crossing_and_multiple_observed_wraps(self):
        samples = [m.MODULUS - 2, 3, m.MODULUS - 1, 4]
        s = m.minimum_sum(samples)
        self.assertEqual(s, m.MODULUS + 6)
        self.assertEqual(self.bound(samples, s + m.MODULUS - 1)['minimum_ticks'], s)
        for upper in (s - 1, s + m.MODULUS, s + m.MODULUS + 1):
            with self.assertRaises(ValueError): self.bound(samples, upper)

    def test_hidden_wrap_plausible_highword(self):
        with self.assertRaises(ValueError): self.bound([100, 200], m.MODULUS + 100)
        with self.assertRaises(ValueError): experimental_log.decode('', 'A', require_chronology=True)

    def test_rounding_uncertainty_and_offset(self):
        self.assertEqual(m.minimum_sum([400, 410]), m.minimum_sum([500, 510]))
        with self.assertRaises(ValueError):
            m.check([0, 10], duration_ns=m.MODULUS + 9, frequency_num=1_000_000_000,
                    frequency_den=1, uncertainty_ns=1)
        with self.assertRaises(ValueError):
            m.check([0, 1], duration_ns=m.MODULUS, frequency_num=1_000_000_001,
                    frequency_den=1, uncertainty_ns=0)

    def test_summary_consistency_and_overflow(self):
        args = dict(duration_ns=10, frequency_num=1_000_000_000,
                    frequency_den=1, uncertainty_ns=0)
        self.assertEqual(m.check_summary(3, 8, 2, 5, **args)['minimum_ticks'], 5)
        for first, last, count, total in [(3, 8, 1, 5), (3, 8, 2, 6),
                                          (0, 0, 2, 1 << 32), (0, 1, 3, 1 << 64)]:
            with self.assertRaises(ValueError):
                m.check_summary(first, last, count, total, **args)

    def test_invalid_inputs(self):
        for samples in ([], [1], [0, 0], [-1, 1], [0, m.MODULUS], [False, 1], [0.0, 1]):
            with self.subTest(samples=samples), self.assertRaises(ValueError): self.bound(samples, 10)
        base = dict(duration_ns=10, frequency_num=1_000_000_000, frequency_den=1, uncertainty_ns=0)
        for key, value in [('duration_ns', None), ('duration_ns', 0), ('frequency_num', 0),
                           ('frequency_num', 1.5), ('frequency_num', float('nan')),
                           ('frequency_num', True), ('frequency_den', 0), ('uncertainty_ns', None),
                           ('uncertainty_ns', -1)]:
            args = dict(base, **{key: value})
            with self.subTest(key=key, value=value), self.assertRaises(ValueError): m.check([0, 1], **args)


if __name__ == '__main__': unittest.main()
