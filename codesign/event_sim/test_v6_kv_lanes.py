import unittest

from .v6_kv_lanes import dot, fractional, signed, storage


class KVTests(unittest.TestCase):
    def test_signed_extremes_and_carry(self):
        for k,q in [(-128,-32767),(-127,32767),(127,-8191),(127,32767)]:
            self.assertEqual(dot([(k,q)]*64),64*k*q)
            self.assertEqual(dot([(k,abs(q))]*128,True),128*k*abs(q))

    def test_sum_across_sign_changes(self):
        row = [(-128,32767)]*16 + [(127,32767)]*16 + [(-1,-173)]*5
        self.assertEqual(dot(row),-16*32767+5*173)
        self.assertEqual(fractional(row),dot(row))

    def test_mixed_signedness_negative_control(self):
        self.assertEqual((-256*((-4)&65535))>>10,-16383)
        self.assertEqual(dot([(-1,-1)]),1)
        self.assertEqual(signed(32768,16),-32768)
        self.assertEqual(fractional([(0,32767)]),0)

    def test_invalid(self):
        for pairs,av in [([(1,32768)],True), ([(1,-1)],True), ([(1,1)]*65,False),
                         ([],False), ([(128,0)],False), ([(1,1)]*129,True)]:
            with self.assertRaises(ValueError):
                dot(pairs,av)

    def test_storage(self):
        self.assertEqual(storage(128)["total_fp32_scale"],835584)
        self.assertEqual(storage(128)["fp16_scale_one_bank"],1191936)
        self.assertEqual(storage(384)["binary16"],4718592)


if __name__ == "__main__":
    unittest.main()
