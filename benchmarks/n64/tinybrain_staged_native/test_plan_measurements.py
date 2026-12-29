"""Exercise the calibration boundary without a console or prerecorded route."""
from pathlib import Path
import json
import os
import tempfile
import unittest

import plan_measurements as m


class Ranking(unittest.TestCase):
    def setUp(self):
        self.context = {"position": 9, "sd_profile": "ordinary"}
        self.slow = dict(plan="1"*64, rom="2"*64, decisions=3, decode_ticks=60,
                         first_ticks=10, total_ticks=75, ring_issue="serial", q4s_backing="q")
        self.fast = dict(self.slow, plan="3"*64, rom="4"*64, decisions=4, decode_ticks=64,
                         first_ticks=100, total_ticks=170, ring_issue="lookahead", q4s_backing="qi")
        self.table = dict(context=self.context, programs=[self.slow, self.fast])

    def test_ranking(self):
        # Slower prefill and longer total. Decode is still faster per decision.
        select = lambda: m.select(self.table, context=self.context, forced=False)
        self.assertEqual(select(), self.fast)
        self.fast.update(decode_ticks=80, total_ticks=185)
        self.assertEqual(select(), self.slow)
        self.slow["decisions"] = 0
        with self.assertRaises(ValueError):
            select()

    def test_unsupported_profile_or_override(self):
        changed = dict(self.context, sd_profile="other")
        self.assertIsNone(m.select(self.table, context=changed, forced=False))
        self.assertIsNone(m.select(self.table, context=self.context, forced=True))

    def test_device_profile_controls_candidates(self):
        tables = json.loads((Path(m.__file__).parent / "development/v6/measurements.json").read_text())
        context = tables[0]["context"]
        for rate, count in (("auto", 5), ("ordinary", 3), ("step5r2-phase4", 2)):
            request = dict(context, sd_profile=rate)
            menu = m.compatible(tables, request)
            self.assertEqual(len(menu["programs"]), count)
            choice = m.select(menu, context=request, forced=False)
            self.assertEqual(choice["sd_profile"], "ordinary" if rate == "ordinary" else "step5r2-phase4")
        for change in (dict(position=99),dict(symbols="other"),dict(observed=False),dict(split_cache=True)):
            self.assertFalse(m.compatible(tables, dict(context, **change))["programs"])

    def test_new_link_carries_features_without_claiming_timing(self):
        tables = json.loads((Path(m.__file__).parent / "development/v6/measurements.json").read_text())
        for profile, target in (("ordinary","ordinary"), ("auto","step5r2-phase4")):
            changed = dict(tables[0]["context"], sd_profile=profile, symbols="new", observed=False)
            menu = m.compatible(tables, changed)
            self.assertFalse(menu["programs"])
            called = []
            def producer(out, options):
                called.append(options)
                return {}, {}
            _, report = m.solve(producer, table=menu, context=changed, out=Path("."),
                                options={"sd_profile":profile})
            self.assertEqual(called, [dict(sd_profile=target, ring_issue="lookahead", q4s_backing="qi")])
            self.assertFalse(report["measurement"]["applied"])
            self.assertNotIn("reference", report["measurement"])
            self.assertEqual(report["measurement"]["timing_status"], "unmeasured")
            for override in (dict(ring_issue="serial"), dict(q4s_backing="q")):
                _, report = m.solve(producer, table=menu, context=changed, out=Path("."),
                                    options=dict(sd_profile=profile, **override))
                self.assertEqual(called[-1], dict(called[0], **override))
                self.assertFalse(report["measurement"]["applied"])
            for key in (dict(position=42),dict(split_cache=True),dict(sd_profile="other")):
                self.assertNotIn("seed", m.compatible(tables,dict(changed,**key)))

    def test_default_matches_fastest_reproducible_plan(self):
        root = Path(m.__file__).parent / "development/v6"
        spec = json.loads((root/"tinybrain-search.json").read_text())
        tables = json.loads((root/spec["measurements"]).read_text())
        bundle = json.loads((root/"bundle.json").read_text())
        context = m.context(root/spec["observed_link"], spec["options"], bundle["observe"], False)
        winner = m.select(m.compatible(tables, context), context=context, forced=False)
        self.assertEqual(winner["rom"], bundle["reference_rom"])
        files = {k: root/v for k, v in bundle["inputs"].items()}
        self.assertEqual(winner["plan"], m.exported_plan(files))

    def test_linked_image_drift_invalidates_timing(self):
        expected = self.fast["rom"]
        self.assertTrue(m.linked_status(expected, expected)["timing_applicable"])
        drift = m.linked_status(expected, self.slow["rom"])
        self.assertFalse(drift["timing_applicable"])
        self.assertEqual(drift["measurement_status"], "stale")

    def test_measured_control_isolated_from_model(self):
        calls = []
        def produce(out, options):
            calls.append(options)
            return {}, {}
        self.slow["plan"] = m.exported_plan({})
        model = {"scope": "partial"}
        _, audit = m.solve(produce, table=self.table, context=self.context,
                            out=Path("."), options={"issue_model":model})
        self.assertEqual(audit["measurement"]["reference"], self.slow)
        self.assertEqual(calls, [dict(ring_issue="lookahead", q4s_backing="qi"),
                                 dict(ring_issue="serial")])

    def test_relink_prices_implementation_and_keeps_unknown_incumbent(self):
        import planner_producer as producer
        source = Path(m.__file__).parent / "development/v6/linked-program.json"
        table = dict(context=self.context, programs=[],
                     seed=dict(q4s_backing="qi", ring_issue="lookahead"))
        prices = {digest: dict(rsp_cycles=100, sd_ticks=0, pi_ticks=0, other_ticks=0)
                  for _,digest in producer.pages.Q4S_ARTIFACTS.values()}
        variant = prices[producer.pages.Q4S_ARTIFACTS["qi"][1]]
        model = dict(scope="one wave", q4s_mask=63, images=prices)
        def produce(out, options):
            path, _, result = producer._q4s_plan(source, options, out)
            self.assertEqual(producer.pages.q4s_choice(producer.read(path))[0],
                             result["q4s_backing"])
            return {}, result
        def run(**options):
            with tempfile.TemporaryDirectory(dir=Path(m.__file__).parent) as tmp:
                _, audit = m.solve(produce, table=table, context=self.context,
                                   out=Path(tmp), options=dict(issue_model=model, **options))
                self.assertFalse(audit["measurement"]["applied"])
                return audit["q4s_backing"]
        self.assertEqual(run(), "qi")
        variant.update(pi_ticks=1)
        self.assertEqual(run(), "q")
        self.assertEqual(run(q4s_backing="qi"), "qi")
        variant.update(pi_ticks=None)
        self.assertEqual(run(), "qi")
        model["q4s_mask"] = 1
        self.assertEqual(run(), "qi")

    def test_drift_reprices_with_normal_solver(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("T64_TEST_DIR", Path(__file__).parent)) as temp:
            out = Path(temp)
            calls = []
            def producer(out, options):
                calls.append(options)
                out.mkdir(exist_ok=True)
                dest = out/"decision.json"
                dest.write_text(json.dumps(dict(linked=str(out), actions=[options.get("ring_issue", "auto")])))
                return {"mixed-issue-plan": dest}, {}
            def run(options):
                return m.solve(producer, table=self.table, context=self.context, options=options, out=out)
            opts = {"position": 9}
            files, audit = run(opts)
            self.assertFalse(audit["measurement"]["applied"])
            self.assertEqual(calls, [dict(opts, ring_issue="lookahead", q4s_backing="qi"),
                                     dict(opts, ring_issue="serial"), opts])
            self.assertIn("auto", files["mixed-issue-plan"].read_text())
            self.slow["plan"] = m._identity({"mixed-issue-plan":dict(actions=["serial"])})
            files, audit = run(opts)
            self.assertEqual(audit["measurement"]["reference"], self.slow)
            self.assertEqual(audit["measurement"]["rejected"], [self.fast["rom"]])
            self.assertIn("serial", files["mixed-issue-plan"].read_text())
            self.fast["plan"] = m._identity({"mixed-issue-plan":dict(actions=["lookahead"])})
            _, audit = run(opts)
            self.assertTrue(audit["measurement"]["applied"])
            _, audit = run(dict(opts, q4s_backing="q"))
            self.assertEqual(audit["measurement"]["reason"], "forced option")

if __name__ == "__main__":
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
