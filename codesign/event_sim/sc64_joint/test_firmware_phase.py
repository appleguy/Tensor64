"""Edited subsets of real phase records check units and the order of events."""
import unittest

from .firmware_phase import check_phase, PHASE, summarize
from .replay_score import records


class FirmwarePhaseTest(unittest.TestCase):
    def setUp(self):
        self.row, = records("FW_PHASE,473,472,1000,28,3,3,48137,13312,4,27,12,10,29,21,262,314",
                            "FW_PHASE", PHASE)
        self.pins = dict(low=3)

    def test_refresh_and_column(self):
        check_phase(self.row,self.pins,472,28,1000)
        extra = dict(self.row, ref=60, word=13313, age_ps=80000, fill=2, low=2)
        check_phase(extra,dict(low=2),472,28,1000)
        result = summarize([self.row,extra])
        self.assertEqual((self.row["column"], self.row["refresh_then_reopen"]), (0,1))
        self.assertEqual((extra["column"], extra["refresh_then_reopen"]), (1,0))
        self.assertEqual(result["shortest"]["low"],3)
        self.assertEqual(result["thinnest"]["low"],2)
        self.assertEqual(result["metrics"]["min_age_ps"],48137)
        self.assertEqual(result["metrics"]["recent_refresh"],1)

    def test_wrong_phase_or_missing_next_word(self):
        for key, bad in (("case",472),("start",473),("pause",0),("shift",3000),
                         ("word",0),("fill",1),("age_ps",0),("low",4)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_phase(dict(self.row, **{key:bad}),self.pins,472,28,1000)
