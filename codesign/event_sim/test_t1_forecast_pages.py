from contextlib import contextmanager, redirect_stderr
import io
import json
import unittest
from unittest.mock import patch

from codesign.event_sim.t1_forecast_pages import (
    allocation, compare, discover, discovery_arms, frontier, replay_selected, run,
)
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
    def test_standalone_comparison_covers_packed_menu(self):
        results = compare(*tapes(), budgets=(48,))
        self.assertEqual(set(results["sizes"][48]),
                         {f"issue{i}_pages{p}" for p in range(5) for i in range(p+1)})
        self.assertFalse(results["rejected"][48])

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

        def small_selected(tape, forecast, *args, **kwargs):
            return replay_selected(demand, hints, *args, **kwargs)

        def invoke(*flags):
            with (patch("sys.argv", ["t1_packed", "--output", "unused.json", *flags]),
                  patch("sys.stdin", io.StringIO(stdin)),
                  patch("pathlib.Path.write_text") as write,
                  patch("codesign.event_sim.t1_forecast_pages.discover", side_effect=small_discover),
                  patch("codesign.event_sim.t1_forecast_pages.replay_selected", side_effect=small_selected),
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

    def test_volume_cli_exports_control_and_actual_selected_positions(self):
        for correct in (False, True):
            with self.subTest(correct=correct):
                demand, hints = tapes()
                case, pred = demand["cases"][0], hints["cases"][0]
                candidates = pred["forecasts"] if correct else [[[10, 11, 12, 13]]*LAYERS]
                demand["cases"] = [dict(case, case=f"t{i}", stop="cap" if i == 63 else "lf")
                                   for i in range(64)]
                hints["cases"] = [dict(case=row["case"], forecasts=candidates) for row in demand["cases"]]
                hints["native_zhash"] = NATIVE_ZHASH
                stdin = json.dumps(demand) + "\n" + json.dumps(hints)
                outputs = {}

                @contextmanager
                def gzip_writer(path, mode):
                    self.assertEqual(mode, "wt")
                    with io.StringIO() as stream:
                        yield stream
                        outputs[path.name] = json.loads(stream.getvalue())

                with (patch("sys.argv", ["t1_packed", "--volume", "--output", "score.json",
                                        "--positions", "positions.json.gz"]),
                      patch("sys.stdin", io.StringIO(stdin)),
                      patch("pathlib.Path.write_text") as write,
                      patch("codesign.event_sim.t1_packed.gzip.open", side_effect=gzip_writer)):
                    main()
                score = json.loads(write.call_args.args[0])
                self.assertEqual(score["position_ledgers"], dict(
                    control="positions.json.gz", selected="positions.selected.json.gz"))
                name = "56-q4-head"
                found = score["forecast_plans"][name]
                expected = "issue3_pages3" if correct else "issue0_pages0"
                self.assertEqual(found["selected"], expected)
                if not correct:
                    self.assertEqual(found["candidates"][expected]["priced_as"], "issue0_pages3")
                selected = score["selected_scenarios"][name]
                self.assertEqual(selected["selection"]["forecast_pages"], 3 if correct else 0)
                self.assertEqual(selected["geometry"], found["candidates"][expected]["geometry"])
                old = outputs["positions.json.gz"][name]
                chosen = outputs["positions.selected.json.gz"][name]
                self.assertEqual(len(chosen), 128)
                self.assertEqual(len(old), len(chosen))
                for a, b in zip(old, chosen):
                    self.assertEqual((a["case"], a["position"], a["stop"], a["pi_B"]),
                                     (b["case"], b["position"], b["stop"], b["pi_B"]))
                    self.assertNotIn("ordered_s", a)
                    if correct:
                        self.assertEqual(a, {k: b[k] for k in a})
                    elif b["position"].startswith("later:"):
                        self.assertGreater(a["issued_B"], 0)
                        self.assertEqual(b["issued_B"], 0)
                later = [row["ordered_s"] for row in chosen if row["position"].startswith("later:")]
                self.assertAlmostEqual(sum(later)/64,
                    score["selected_metrics"]["56_q4_head_all_later_ordered_s"])

    def test_positions_require_volume_before_writing(self):
        for flag in ("--positions", "--selected-positions"):
            with (patch("sys.argv", ["t1_packed", "--output", "score.json", flag, "rows.json.gz"]),
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm,
                  patch("codesign.event_sim.t1_packed.gzip.open") as output):
                main()
            self.assertEqual(cm.exception.code, 2)
            output.assert_not_called()

    def test_explicit_selected_api_checks_saved_placement_and_price(self):
        plan, _, _ = discover(*tapes(), 48, "q4-head")
        selection = plan["candidates"][plan["selected"]]
        replay_selected(*tapes(), 48, "q4-head", json.loads(json.dumps(selection)))
        drift = dict(selection, geometry=dict(selection["geometry"], end=0))
        with self.assertRaisesRegex(ValueError, "changed geometry"):
            replay_selected(*tapes(), 48, "q4-head", drift)
        selection["cohorts"]["all"]["later"]["totals"]["ordered_s"] += 1
        with self.assertRaisesRegex(ValueError, "changed ordered"):
            replay_selected(*tapes(), 48, "q4-head", selection)
