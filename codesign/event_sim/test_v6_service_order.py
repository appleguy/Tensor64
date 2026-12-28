"""Frozen depth control and fee placement, independent of any future token."""
import unittest

from . import v6_service_order as s
from .v6_early_slates import configuration


class Order(unittest.TestCase):
    def setUp(self):
        def control(target, normal, upper):
            fee=dict(nominal=normal, high=upper, selector=normal)
            return dict(target=target, rom_zhash=s.PINS[target], hz=s.HZ,
                evidence="MEASURED-PHYS",transfer_assumption=dict(changed=fee,unchanged=fee),
                pairs=dict(lookup=dict(ranges=dict(lookup=[58,100])),
                           order=dict(median=dict(excluding_pi=1016.5),ranges=dict(excluding_pi=[138,1963]))))
        self.table=dict(entries={"288":[228]*625,"420":[228]*625})
        self.table["entries"]["288"][619]=180
        self.table["entries"]["420"][460]=99
        self.q4=control(s.Q4,58,100)
        self.q6=control(s.Q6,1545,3118)
        self.cal=s.calibration(self.table,self.q4,self.q6)

    def test_rank_addresses_and_fees(self):
        owners=tuple(tuple(range(10*i,10*i+n)) for i,n in enumerate((4,4,3,4)))
        self.assertEqual(s.bind(self.cal,"lookup",288,owners),((0,1,3,2),58,58))
        self.assertEqual(s.bind(self.cal,"indexed",288,owners),((0,1,3,2),1075,58))
        self.assertEqual(s.bind(self.cal,"upper",288,owners),((0,1,3,2),2063,58))
        self.assertEqual(s.bind(self.cal,"free",288,owners),((0,1,3,2),0,0))
        self.assertEqual(s.bind(None,"",288,owners),((0,1,2,3),0,0))
        owners=tuple(tuple(range(n)) for n in (3,3,2,0))
        self.assertEqual(s.bind(self.cal,"lookup",420,owners)[0],(3,0,2,1))
        self.assertEqual(s.bind(self.cal,"lookup",288,owners)[0],s.IDENTITY)

    def test_arms(self):
        self.assertEqual(configuration("ringvalue611+row32.lookup"),("ringvalue611","row32"))
        self.assertEqual(configuration("fit611.upper"),("fit611",""))
        for name in ("fixed.lookup","ringvalue611.unknown","ringvalue611..indexed"):
            with self.assertRaises(ValueError):
                configuration(name)

    def test_table_only_has_permutations(self):
        self.table["entries"]["288"][13]=255
        with self.assertRaises(ValueError):
            s.calibration(self.table,self.q4,self.q6)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.160
