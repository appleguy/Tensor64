import unittest
from unittest.mock import patch

from codesign.event_sim.t1_forecast_pages import allocation, run
from codesign.event_sim.t1_packed import PAGE, grant_prefixes, placement, replay
from codesign.event_sim.t1_traffic import LAYERS, MIB


def tapes():
    prefill = [[0, 1, 2, 3] for _ in range(LAYERS)]
    later = [[4, 5, 6, 7] for _ in range(LAYERS)]
    demand = {"cases": [dict(case="x", prompt=[1], predictions=[2, 206],
                            stop="lf", routes=[prefill, later])]}
    forecast = {"cases": [dict(case="x", forecasts=[later])]}
    return demand, forecast


class ForecastPagesTest(unittest.TestCase):
    def test_one_issued_with_one_page_and_extra_resident(self):
        tape, forecast = tapes()
        held, before = run(tape, forecast, 48, "q4-head", 1, 3)
        released, after = run(tape, forecast, 48, "q4-head", 1, 1)
        self.assertEqual(list(held["geometry"]["slots_by_size"].values()), [47])
        self.assertEqual(list(released["geometry"]["slots_by_size"].values()), [48])
        for rows in (before, after):
            self.assertEqual(rows[0][3]["issued_B"], 0)
            self.assertEqual(rows[1][3]["issued_B"], LAYERS*PAGE)
            self.assertEqual(rows[1][3]["useful_B"], LAYERS*PAGE)
        self.assertEqual(before[1][3]["pi_B"], after[1][3]["pi_B"])

    def test_four_writes_require_four_pages_and_a_long_enough_window(self):
        tape, forecast = tapes()
        ordinary = replay(tape, forecast, 48, kind="q4-head", forecast_limit=4, forecast_pages=4)
        self.assertEqual(ordinary["cohorts"]["all"]["later"]["issued_B"], LAYERS*3*PAGE)
        with patch("codesign.event_sim.t1_packed.SD", 40_000_000):
            fast = replay(tape, forecast, 48, kind="q4-head", forecast_limit=4, forecast_pages=4)
        self.assertEqual(fast["cohorts"]["all"]["later"]["issued_B"], LAYERS*4*PAGE)
        with self.assertRaisesRegex(ValueError, "exceeds reserved"):
            replay(tape, forecast, 48, forecast_limit=3, forecast_pages=1)
        with self.assertRaisesRegex(ValueError, "must be in"):
            replay(tape, forecast, 48, forecast_limit=5)

    def test_zero_pages_and_no_permanent_space_still_serve_four_misses(self):
        geo = allocation(48, "q4-head", 0)
        size = next(iter(geo["pools"]))
        # Fix the remaining space at exactly four bypass packets.
        fixed = 48*MIB-5*size
        geo = placement(48, fixed, [size], forecast_pages=0)
        self.assertEqual(geo["forecast"], [])
        self.assertEqual(geo["slots_by_size"][size], 0)
        self.assertEqual(len(geo["bypass"]), 4)
        for row in run(*tapes(), 48, "q4-head", 0, 0)[1]:
            self.assertEqual(row[3]["issued_B"], 0)
            self.assertEqual(row[3]["setup_s"], 0)

    def test_grant_rejects_orphan_or_alias(self):
        for posted in [(((0, 1), PAGE), ((0, 1), 2*PAGE)),
                       (((0, 1), PAGE), ((0, 2), PAGE))]:
            with self.assertRaisesRegex(ValueError, "duplicate"):
                grant_prefixes(posted, 1)

    def test_default_reservation_is_exactly_three(self):
        args = (*tapes(), 48)
        self.assertEqual(replay(*args), replay(*args, forecast_limit=3, forecast_pages=3))
