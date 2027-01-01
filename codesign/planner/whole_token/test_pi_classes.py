import unittest
from prices import BuildPrices


class DirectPIPriceTest(unittest.TestCase):
    def test_common_polled_profile_coexists_with_build_queue_price(self):
        queued = dict(rate_MBps=50.8, fixed_us=13.5, handover_us=5.8, irq_us=None)
        polled = dict(rate_MBps=50.92, fixed_us=1.612, handover_us=0, irq_us=0)
        machine = dict(pi=dict(classes={"polled": polled}),
                       build_prices={"build": dict(source="probe", pi={"queue": queued}, sd={})})
        prices = BuildPrices(dict(sd_clock_mhz=100, build="build", stages=[]), machine)
        self.assertAlmostEqual(prices.transfer(dict(pi_class="polled")).occupancy(248),
                               1.612 + 248/50.92)
        self.assertEqual(prices.transfer(dict(pi_class="queue")).handover_us, 5.8)
