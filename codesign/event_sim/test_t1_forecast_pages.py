import io
import json
import unittest
from unittest.mock import patch

from codesign.event_sim.t1_forecast_pages import allocation, discover, discovery_arms, frontier, run
from codesign.event_sim.t1_packed import NATIVE_ZHASH, PAGE, grant_prefixes, main, placement, replay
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
        with patch("codesign.event_sim.t1_packed.SD", 10_000_000):
            slow = replay(tape, forecast, 48, kind="q4-head", forecast_limit=4, forecast_pages=4)
        self.assertEqual(slow["cohorts"]["all"]["later"]["issued_B"], LAYERS*PAGE)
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

    def test_discovery_reuses_timing_but_keeps_reclaimed_space(self):
        plan, control, disabled = discover(*tapes(), 48, "q4-head")
        self.assertEqual(len(plan["candidates"]), 15)
        self.assertLess(plan["distinct_replays"], 15)
        self.assertEqual(plan["donor_issue_capacity"], 3)
        candidates = plan["candidates"]
        large = candidates["issue4_pages4"]
        tight = candidates["issue3_pages3"]
        self.assertEqual(large["priced_as"], "issue3_pages3")
        self.assertEqual(tight["geometry"]["slack_B"] - large["geometry"]["slack_B"], PAGE)
        self.assertEqual(large["cohorts"], tight["cohorts"])
        self.assertNotIn("issue4_pages4", frontier(candidates))
        self.assertEqual(control, replay(*tapes(), 48, kind="q4-head"))
        self.assertEqual(disabled, replay(*tapes(), 48, kind="q4-head", enable=False))
        # Faster service admits the fourth grant and must price it independently.
        with patch("codesign.event_sim.t1_packed.SD", 40_000_000):
            capacity, arms, _ = discovery_arms(48, "q4-head")
        self.assertEqual(capacity, 4)
        self.assertNotEqual(arms["issue4_pages4"][-1], arms["issue3_pages3"][-1])
        # A different slot count is never an alias, even with the same issue cap.
        _, arms, _ = discovery_arms(48, "q4-head")
        self.assertNotEqual(arms["issue1_pages1"][-1], arms["issue1_pages3"][-1])

    def test_normal_cli_adds_discovery_and_explicit_flags_pin(self):
        demand, hints = tapes()
        demand["cases"].append(dict(demand["cases"][0], case="y", stop="cap"))
        hints["cases"].append(dict(hints["cases"][0], case="y"))
        payload = dict(demand, cases=demand["cases"]*32)
        stdin = json.dumps(payload) + "\n" + json.dumps(dict(hints, native_zhash=NATIVE_ZHASH))
        # Keep real scheduling/placement and reduce only the fixture panel at the CLI boundary.
        def small_discover(tape, forecast, *args, **kwargs):
            return discover(demand, hints, *args, **kwargs)

        def small_replay(tape, forecast, *args, **kwargs):
            return replay(demand, hints, *args, **kwargs)

        def invoke(*flags):
            with (patch("sys.argv", ["t1_packed", "--output", "unused.json", *flags]),
                  patch("sys.stdin", io.StringIO(stdin)),
                  patch("pathlib.Path.write_text") as write,
                  patch("codesign.event_sim.t1_forecast_pages.discover", side_effect=small_discover),
                  patch("codesign.event_sim.t1_packed.replay", side_effect=small_replay)):
                main()
            return json.loads(write.call_args.args[0])

        default = invoke()
        self.assertIn("selected", default["forecast_plans"]["48-packed"])
        explicit = invoke("--forecast-pages", "1")
        self.assertNotIn("forecast_plans", explicit)
        self.assertEqual(default["scenarios"].keys(), explicit["scenarios"].keys())
        for state, expected in ((default, 3), (explicit, 1)):
            lo, hi = state["scenarios"]["48-packed"]["geometry"]["regions"]["forecast"]
            self.assertEqual(hi-lo, expected*PAGE)
