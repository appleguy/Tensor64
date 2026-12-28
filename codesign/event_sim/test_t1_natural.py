"""Synthetic free replies exercise the same parent replay used on natural inputs."""

import unittest

from .t1_natural import (LF, compare, evaluate, ordered, paired_inputs, request_costs,
                         validate)


def tape(*examples):
    rows, forecasts = [], []
    for case, prompt_size, count, stop in examples:
        hint = [list(range(4)) for _ in range(12)]
        ids = [9] * count
        if stop == "lf":
            ids[-1] = LF
        rows.append(dict(case=case, prompt=[42]*prompt_size, predictions=ids,
                         stop=stop, routes=[hint]*(prompt_size+count-1)))
        forecasts.append(dict(case=case, forecasts=[hint]*(count-1)))
    return {"cases": rows}, {"cases": forecasts}


def data():
    return dict(q6=tape(("b01", 34, 1, "lf"), ("b02", 125, 2, "lf"), ("b03", 126, 2, "cap")),
                q4=tape(("b03", 126, 2, "cap"), ("b02", 125, 3, "cap"), ("b01", 34, 3, "lf")))


class TestNatural(unittest.TestCase):
    def test_prompt_order_and_divergent_stops(self):
        report = evaluate(data(), cross=True, budgets=(48,))["capacities"]["48"]
        pairs = report["paired"]
        self.assertEqual(set(pairs), {"all", "lf_lf", "lf_cap", "cap_cap"})
        for arm, (n, completed) in {"q6": (5, 2), "q4": (8, 1)}.items():
            by_arm = pairs["all"][arm]
            self.assertEqual((by_arm["lf"], by_arm["decisions"]), (completed, n))
            self.assertEqual(by_arm["later"]["positions"], n-3)
            self.assertEqual(by_arm["prefill"]["positions"], 3)
            self.assertEqual(by_arm["prompt"], 285)
            self.assertEqual(report["own"][arm]["lf"]["requests"], completed)
            self.assertAlmostEqual(by_arm["total_s"], sum(
                r[f"{arm}_seconds"] for r in report["requests"]))
            self.assertAlmostEqual(report["including_startup"][arm]["once_s"],
                                   by_arm["total_s"] + report["startup"][arm]["seconds"])
            self.assertAlmostEqual(report["including_startup"][arm]["per_request_s"],
                                   by_arm["total_s"] + 3*report["startup"][arm]["seconds"])
        self.assertEqual(pairs["lf_lf"]["q6"]["later_s_per_position"], None)
        self.assertEqual(pairs["lf_cap"]["q4"]["decisions"], 3)
        self.assertEqual(report["fixed_history_cross"]["q6_history_q4_geometry"]["decisions"], 5)
        self.assertEqual(pairs["all"]["q4_faster"] + pairs["all"]["q6_faster"] +
                         pairs["all"]["ties"], 3)
        self.assertAlmostEqual(pairs["all"]["q4_minus_q6_s"],
                               sum(g["q4_minus_q6_s"] for k, g in pairs.items() if k != "all"))

    def test_self_control_different_tables(self):
        inputs = tape(("b01", 3, 4, "lf"))
        a = evaluate(dict(q6=inputs, q4=inputs), cross=True)
        for m in ("48", "56"):
            sim = a["capacities"][m]
            self.assertEqual(sim["paired"]["all"]["q6"],
                             sim["fixed_history_cross"]["q4_history_q6_geometry"])
            self.assertEqual(sim["paired"]["all"]["q4"],
                             sim["fixed_history_cross"]["q6_history_q4_geometry"])
            self.assertEqual(sim["requests"][0]["q6_later_pi_B"] -
                             sim["requests"][0]["q4_later_pi_B"],
                             3*(7176960-3981312+630-432))

    def test_reject_input_drift(self):
        cases = data()
        cases["q4"][0]["cases"][0]["prompt"][0] = 3
        with self.assertRaisesRegex(ValueError, "different prompt"):
            paired_inputs(cases)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(*tape(("b01", 1, 2, "lf"), ("b01", 1, 2, "lf")))
        with self.assertRaisesRegex(ValueError, "stopping"):
            validate(*tape(("b01", 100, 3, "cap")))
        for field in ("route", "forecast", "early"):
            demand, hints = tape(("b01", 2, 3, "lf"))
            if field == "route":
                demand["cases"][0]["routes"].pop()
            elif field == "forecast":
                hints["cases"][0]["forecasts"][0][0] = [0, 1, 2, 2]
            else:
                demand["cases"][0]["predictions"][0] = LF
            with self.assertRaises(ValueError):
                validate(demand, hints)

    def test_preserve_multiple_prefill_chunks_and_last_decision(self):
        demand, hints = tape(("b11", 35, 4, "lf"))
        index = validate(demand, hints)
        _, control, rows = ordered(demand, hints, 48, "q4-head")
        self.assertEqual([r["position"] for r in rows],
                         ["prefill:0", "prefill:32", "later:1", "later:2", "later:3"])
        req = request_costs(index, rows)
        total = req["b11"]["seconds"]
        self.assertAlmostEqual(total, sum(r["ordered_s"] for r in rows))
        self.assertEqual(req["b11"]["later"]["pi_B"],
                         control["cohorts"]["all"]["later"]["totals"]["pi_B"])
        self.assertEqual(compare(dict(q6=req, q4=req))[0]["all"]["ties"], 1)
        for bad in (rows[1:], rows[:-1], rows+rows[-1:]):
            with self.assertRaisesRegex(ValueError, "choices"):
                request_costs(index, bad)


if __name__ == "__main__":
    unittest.main()
