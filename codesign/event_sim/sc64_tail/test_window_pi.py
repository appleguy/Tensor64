import unittest

from .window_pi import MIB, HALF, predict, predicted_pieces, transfer, wire_rates
from ..v6_window import ATTENTION, BAND, attention


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.fit = dict(slope=1, extra=.5, phase=(150,400), intercept=10,
                        launch=20, first=300, second=100, gap=40)

    def test_spatial_and_temporal_edges(self):
        def price(vi, addr=MIB, size=100):
            return transfer(self.fit, vi, 0, addr, size, "placed")
        self.assertEqual(price(250), 160)
        self.assertEqual(price(250, MIB-50), 135)
        self.assertEqual(price(250, MIB-100), 110)
        self.assertEqual(price(400), 110)
        self.assertEqual(price(149, size=HALF+20), HALF+40)
        self.assertEqual(price(399, size=HALF), HALF+HALF/3+10)
        self.assertEqual(price(510), 110)

    def test_known_inputs_only(self):
        c = dict(pi=[dict(dram=MIB, bytes=100)]*43, post_count=240, watch=dict(vi_in=200))
        self.assertEqual(predict(c, self.fit, "placed")[0], 300+29*180+28*40)

    def test_relocated_region_and_join_calendar(self):
        def active(address):
            return transfer(self.fit, 196, 0, address, 100, "placed", region=(2*MIB, 3*MIB))
        self.assertEqual([active(a) for a in (MIB, 2*MIB-40, 2*MIB, 3*MIB-40, 3*MIB)],
                         [110, 140, 160, 130, 110])
        c = dict(pi=[dict(dram=2*MIB, bytes=100)]*43, post_count=240, watch=dict(vi_in=196))
        ends = [end for _, end in predicted_pieces(c, self.fit, "placed", region=(2*MIB,3*MIB))]
        self.assertEqual([ends[28], ends[-1]], predict(c, self.fit, "placed"))

    def test_straddling_slots_default_and_extrapolation(self):
        slots = (0x1fd000, 0x20b000)
        self.assertEqual(wire_rates(self.fit, slots, duty=0)[ATTENTION], 1)
        rates = wire_rates(self.fit, slots, duty=1)
        self.assertEqual(rates[ATTENTION], 1+.5*12288/BAND)
        self.assertEqual(rates[ATTENTION+BAND], 1)
        full = wire_rates(self.fit, slots, duty=1, limit=8*MIB)
        self.assertEqual(set(full.values()), {1.5})
        base = dict(slope=1, launch=74, join=38, after_length=4)
        a = attention(0, base)
        b = attention(0, dict(base, wire_rates={}))
        self.assertEqual(a, b)
        c = attention(0, dict(base, wire_rates=full))
        self.assertGreater(c["count"], a["count"])
        self.assertEqual(a["transfers"][0]["wire"], c["transfers"][0]["wire"])
