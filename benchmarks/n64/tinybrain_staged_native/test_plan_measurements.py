"""Exercise the calibration boundary without a console or prerecorded route."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import plan_measurements as m


class WholeRun(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(position=25, observed=True, split_cache=False, bundle_metadata="workload")
        self.table = dict(schema="whole-run-v1", context=self.ctx, incumbent="base",
                          score="score.json", programs=[])
        parity = dict(ids=True, state=True, waves=True, media=True, phase_traffic=True,
                      prefill_routes=True, warm_ranks_and_scores=True)
        self.score = dict(hz=100, arms={}, matched_parity=parity,
                          historical_parity={"base": dict(parity, warm_ranks_and_scores=None)})
        for name, total, warm in (("base",100,50), ("probe",110,40), ("alt",90,45)):
            rom = name[0] if name != "probe" else "c"
            rom *= 64
            self.table["programs"].append(dict(variant=name, arm=name, historical=name=="base",
                bundle=name, rom=rom, guest_mode="q6-down-pair", text_placement=None,
                final_map=name+".nm", final_symbols=name, symbols="scout", plan="shared"))
            self.score["arms"][name] = dict(
                capture=dict(rom_zhash=rom, result=dict(physical=True, hz=100, rom_zhash=rom,
                    ids=dict(steps=1, stop=1, prefill=13, t1=7, total=total))),
                phase_counts=[dict(i=1, wall=total-warm-5, op6=7), dict(i=2, wall=warm, op6=5)],
                summary=dict(handback_count=total, steps=1, stop=1, idle_verified=True,
                             prefill_count=total-warm-5, warm_total_count=warm))

    def choose(self, objective="answer"):
        def read(path):
            if path.suffix == ".nm":
                return path.stem
            return json.dumps(self.table if path.name == "menu.json" else self.score)
        def details(path, reference, **identity_options):
            return dict(self.ctx,schedule=path.name), "shared", "scout", SimpleNamespace(pages=["strip"]*8)
        with (patch.object(Path,"read_text",read), patch.object(m,"_identity",lambda s:s),
              patch.object(m,"_linked_bundle_details",details)):
            return m.select_linked_bundle(Path("menu.json"), objective=objective)[1]

    def test_total_not_local_gain(self):
        with self.assertRaisesRegex(ValueError,"answer"):
            self.choose("decode")
        result = self.choose()
        self.assertEqual(result["variant"], "alt")
        self.assertEqual(result["fallback"]["measured_reference"], "b"*64)
        self.assertEqual(result["clocks"]["alt"]["handback_count"], 90)
        self.table["programs"].pop()
        self.assertEqual(self.choose()["variant"], "base")  # faster decode loses on handback

    def test_ties(self):
        def total(n):
            arm = self.score["arms"]["probe"]
            arm["summary"]["handback_count"] = arm["capture"]["result"]["ids"]["total"] = n
            arm["summary"]["prefill_count"] = arm["phase_counts"][0]["wall"] = n-45
        total(90)
        self.assertEqual(self.choose()["variant"], "alt")
        self.table["programs"].reverse()
        self.assertEqual(self.choose()["variant"], "alt")
        self.table["programs"].pop(0)
        total(100)
        self.assertEqual(self.choose()["variant"], "base")

    def test_unmatched_inputs_keep_incumbent(self):
        row = self.table["programs"][-1]
        arm = self.score["arms"]["alt"]
        for obj,key,bad in ((row,"symbols","final"), (row,"final_symbols","probe"),
                            (row,"plan","other"), (row,"guest_mode",None), (row,"rom","b"*64),
                            (row,"text_placement",{"schema":"unknown"}),
                            (arm,"phase_counts",[]), (arm["summary"],"idle_verified",False),
                            (self.score["matched_parity"],"waves",False),
                            (self.score["matched_parity"],"media",False),
                            (self.score["historical_parity"]["base"],"prefill_routes",False),
                            (self.score["historical_parity"]["base"],"warm_ranks_and_scores",False)):
            with self.subTest(key=key), patch.dict(obj,{key:bad}):
                result = self.choose()
                self.assertEqual((result["variant"],result["clocks"]), ("base",{}))
        del arm["phase_counts"][0]["op6"]
        self.assertEqual(self.choose()["variant"], "base")
        with patch.dict(self.table["programs"][0], text_placement={"schema":"unknown"}):
            with self.assertRaisesRegex(ValueError, "placement"):
                self.choose()

    def test_compact_clock_checks_each_nested_operator(self):
        phase = dict(ticks=100, rail=dict(sd=10, pi=10), operators={
            "activation": dict(wall=20, reader=30, sd=5, pi=5),
            "head": dict(wall=80, reader=20, sd=5, pi=5),
        })
        result = dict(phases=[phase], ids=dict(total=110))
        with self.assertRaisesRegex(ValueError, "nested"):
            m._compact_price(result)
        phase["operators"]["activation"]["reader"] = 20
        self.assertEqual(m._compact_price(result), dict(
            kernel_ticks=60, sd_ticks=10, pi_ticks=10, other_ticks=30, rsp_cycles=None))

    def test_rebind_accepts_only_verified_action_and_link(self):
        row = self.table["programs"][-1]
        bundle = Path(row["bundle"])
        actions = {"context": self.ctx, "plan": "action-plan", "symbols": "scout"}
        self.score.update(schema=m.PORTABLE_SCORE, identity=m.PORTABLE_IDENTITY, incumbent="base",
                          recipes={"alt": m._recipe_binding(row)}, action_bindings={"alt": actions})
        self.score["arms"]["alt"]["price"] = dict(kernel_ticks=60, sd_ticks=10, pi_ticks=10, other_ticks=10)
        sdk = dict(fallback=False, linked_rom=row["rom"], final_symbols=row["final_symbols"],
                   built=dict(bundle=str(bundle), rom=row["rom"], symbols=row["final_symbols"]))

        def replay(final_nm=None):
            return m.rebind_linked_recipe(self.score, "alt", bundle=bundle, sdk_outcome=sdk,
                                          guest_mode=row["guest_mode"], text_placement=None,
                                          final_nm=final_nm)

        with patch.object(m, "_action_binding", return_value=actions) as action:
            self.assertEqual(replay()["clocks"]["handback_count"], 90)
            action.return_value = dict(actions, plan="changed")
            with self.assertRaisesRegex(ValueError, "normalized actions"):
                replay()
        with patch.dict(sdk, fallback=True):
            with self.assertRaisesRegex(ValueError, "did not verify"):
                replay()
        with patch.dict(sdk["built"], rom="f"*64), patch.dict(sdk, linked_rom="f"*64):
            with self.assertRaisesRegex(ValueError, "SDK recipe"):
                replay()
        final_actions = dict(actions, final=True)
        self.score["action_bindings"]["alt"] = final_actions
        with (patch.object(m, "_identity", side_effect=lambda value: value),
              patch.object(m, "_action_binding", return_value=final_actions) as action):
            self.assertEqual(replay("alt")["clocks"]["handback_count"], 90)
            self.assertEqual(action.call_args.kwargs["final_nm"], "alt")
            for bad in (None, "moved"):
                with self.assertRaisesRegex(ValueError, "verified SDK symbol map"):
                    replay(bad)
            dense = dict(windows=[[0, 64]], issues=[True], early=True)
            self.score["recipes"]["alt"]["dense_action"] = dense
            waves = dict(audit=dict(index=0, rows=[dense]))
            reads = [json.dumps(dict(inputs={"token-waves": "waves.json"})), json.dumps(waves)]
            with patch.object(Path, "read_text", side_effect=reads):
                self.assertEqual(replay("alt")["dense_action"], dense)
            for field, changed in (("windows", [[16, 80]]), ("issues", [False])):
                reads[1] = json.dumps(dict(audit=dict(index=0, rows=[dict(dense, **{field: changed})])))
                with patch.object(Path, "read_text", side_effect=reads):
                    with self.assertRaisesRegex(ValueError, "windows or issue"):
                        replay("alt")

    def test_joint_rebound_keeps_complete_assignments_and_incumbent(self):
        self.score["recipes"] = {name: dict(variant=name) for name in ("base", "alt")}
        self.score["incumbent"] = "base"
        control = dict(variant="base", ids=(13, 7), clocks=dict(handback_count=100),
                       price=dict(kernel_ticks=50, sd_ticks=20, pi_ticks=20, other_ticks=10),
                       dense_action=dict(windows=[[0, 64]], issues=[False], early=False))
        alt = dict(control, variant="alt", clocks=dict(handback_count=90),
                   price=dict(control["price"], sd_ticks=10),
                   dense_action=dict(windows=[[64, 128]], issues=[True], early=True))
        self.assertEqual(m.select_rebound_recipe(self.score, [control, alt])["variant"], "alt")
        for changed in (dict(alt, ids=(14, 7)), dict(alt, dense_action=None),
                        dict(alt, dense_action=dict(alt["dense_action"], issues=[]))):
            self.assertEqual(m.select_rebound_recipe(self.score, [control, changed])["clocks"], {})
        tie = dict(alt, clocks=control["clocks"], price=control["price"])
        self.assertEqual(m.select_rebound_recipe(self.score, [tie, control])["variant"], "base")

    def test_q6h_requires_exact_price_before_kernel_binding(self):
        inputs = dict(program={"visits": [1]}, description={"layers": 2},
                      workload=SimpleNamespace(prompt=(1, 2), cap=2), linked="nm",
                      split={"issues": [True]}, whole={"home": [16, 32]})
        scope = dict(epochs=[3, 7], live=[[1024, 2048]])
        price = dict(binding=m.q6h_price_binding(**inputs, **scope),
                     epochs=scope["epochs"], ordinary_ticks=100, resident_ticks=90,
                     activation_bytes_saved=288, source="synthetic test")
        offer = dict(live=scope["live"], price=price)
        plan = {"epochs": [3, 7]}
        with patch.dict(sys.modules, q6h_control=SimpleNamespace(bind=lambda **kwargs: plan)):
            result, basis = m.select_q6h(offer=offer, **inputs)
            self.assertIs(result, plan)
            self.assertEqual(basis["ordinary_ticks"] - basis["resident_ticks"], 10)
            for change in (dict(split={"issues": [False]}), dict(linked="moved"),
                           dict(whole={"home": [32, 48]})):
                self.assertIsNone(m.select_q6h(offer=offer, **(inputs | change))[0])
            for change in (dict(price=None), dict(live=[]),
                           dict(price=dict(price, resident_ticks=100))):
                self.assertIsNone(m.select_q6h(offer=offer | change, **inputs)[0])
        with patch.dict(sys.modules, q6h_control=SimpleNamespace(bind=lambda **kwargs: None)):
            self.assertIsNone(m.select_q6h(offer=offer, **inputs)[0])

    def test_final_action_identity_keeps_queue_reservation_and_imem_visits(self):
        def identity(candidate):
            whole = dict(rolling_pages=list(range(4)), image="image", rolling_domain={})
            full = dict(whole, rolling_pages=list(range(8)))
            docs = {
                "imem-plan": dict(scope=candidate, visits=[1]),
                "token-waves": dict(cart_selection=candidate),
                "whole-schedule": whole,
                "kernel-choices": dict(queue_envelope=dict(contents=dict(full, scope=candidate))),
            }
            if candidate == "moved":
                docs["kernel-choices"]["queue_envelope"]["contents"]["rolling_pages"][-1] = 8
            elif candidate == "changed":
                docs["imem-plan"]["visits"] = [2]
            m._normalize_final_actions(docs, "final nm")
            return docs

        self.assertEqual(identity("historical"), identity("rebound"))
        self.assertNotEqual(identity("historical"), identity("moved"))
        self.assertNotEqual(identity("historical"), identity("changed"))

    def test_portable_router_locator_does_not_change_timing_identity(self):
        choices = Path("kernel-choices.json")

        def identity(directory, ticks):
            evidence = directory + "/router.json"
            options = dict(router_prices=evidence, basis=dict(router=dict(prices=dict(source=evidence))))
            with (patch.object(Path, "read_text", side_effect=[
                    json.dumps(options), json.dumps(dict(source=evidence, rows=[ticks]))]),
                  patch.object(m, "_identity", side_effect=lambda value: value)):
                return m.exported_plan({"kernel-choices": choices}, portable=True)

        self.assertEqual(identity("/original", 11), identity("/relocated", 11))
        self.assertNotEqual(identity("/original", 11), identity("/relocated", 12))

    def test_action_identity_selects_dense_recipe_by_content(self):
        first = dict(windows=[[0, 65536]], issues=[False], early=False, program=["serial"])
        second = dict(windows=[[0, 65536], [65536, 131072]], issues=[True],
                      early=True, program=["early"])

        def identity(rows, index):
            waves = dict(waves=[], audit=dict(rows=rows, index=index))
            with (patch.object(Path, "read_text", return_value=json.dumps(waves)),
                  patch.object(m, "_identity", side_effect=lambda value: value)):
                return m.exported_plan({"token-waves": Path("waves.json")}, rebind=True)

        self.assertEqual(identity([first, second], 1), identity([second], 0))
        self.assertNotEqual(identity([first, second], 1), identity([first, second], 0))

    def test_action_identity_ignores_only_imem_map_locator(self):
        def identity(link, visits, rebind):
            imem = dict(linked=link, visits=visits)
            with (patch.object(Path, "read_text", return_value=json.dumps(imem)),
                  patch.object(m, "_identity", side_effect=lambda value: value)):
                return m.exported_plan({"imem-plan": Path("imem.json")}, rebind=rebind)

        self.assertEqual(identity("old.nm", [1], True), identity("new.nm", [1], True))
        self.assertNotEqual(identity("old.nm", [1], True), identity("new.nm", [2], True))
        self.assertNotEqual(identity("old.nm", [1], False), identity("new.nm", [1], False))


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

    def test_feature_selection_prices_only_the_matched_pair(self):
        rows = [dict(self.slow, variant="stock"), dict(self.fast, decisions=3, variant="paired")]
        menu = dict(context=self.context, programs=rows)
        def proposal(ctx):
            return m.variant_proposal(menu, ctx, ("stock", "paired"))
        self.assertIsNone(proposal(dict(self.context, position=8)))
        self.assertEqual(proposal(self.context), "stock")
        rows[1].update(decode_ticks=45)
        self.assertEqual(proposal(self.context), "paired")
        self.assertEqual(m.variant_proposal(menu, self.context, ("stock", "paired"),
                                            objective="answer"), "stock")
        rows[1].update(decisions=2)
        with self.assertRaisesRegex(ValueError, "matched reference"):
            proposal(self.context)

    @unittest.skipUnless(os.environ.get("T64_Q6D_PAIR_FIXTURES"), "requires the linked physical pair")
    def test_linked_bundle_cli_with_synthetic_prices(self):
        root = Path(os.environ["T64_Q6D_PAIR_FIXTURES"]).resolve()
        rows = []
        for variant, rom, first, decode, total in (
            ("control", "ee33c61efd3b86afbbb83739b9f522eb45a85eed444eca445b98fd55e8bb2eaf", 10, 60, 75),
            ("bound", "bdcd17aae48d5f52bd6741b230ee817fe2593f05808862cce3694d857421c42c", 50, 45, 100),
        ):
            bundle = root / variant / "bundle.json"
            context, plan, symbols = m.linked_bundle_identity(bundle)
            rows.append(dict(variant=variant, rom=rom, bundle=str(bundle), plan=plan, symbols=symbols,
                             first_ticks=first, decode_ticks=decode, total_ticks=total, decisions=3))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            import planner_build
            table = Path(tmp) / "synthetic-comparison.json"
            data = dict(context=context, programs=rows)
            table.write_text(json.dumps(data))
            cli = Path(__file__).with_name("planner_build.py")
            command = [sys.executable, "-B", str(cli), "--measured-bundles", str(table), "--check"]
            for objective, row in zip(("answer", "decode"), rows, strict=True):
                result = subprocess.run([*command, "--objective", objective], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["measured_bundle"],
                                 dict(variant=row["variant"], objective=objective, bundle=row["bundle"],
                                      measured_reference=row["rom"], timing_scope="reference only",
                                      guest_mode="q6-down-pair"))
                build = [str(cli), "--measured-bundles", str(table), "--objective", objective]
                with (patch.object(sys, "argv", build), patch.object(sys, "path", sys.path.copy()),
                      patch.object(planner_build.subprocess, "call", return_value=0) as launch,
                      redirect_stdout(StringIO())):
                    self.assertEqual(planner_build.main(), 0)
                self.assertEqual(launch.call_args.kwargs["env"]["T64_Q6D_PAIR"], "1")
                flags = launch.call_args.args[0]
                self.assertEqual(Path(flags[flags.index("--imem-plan") + 1]).parent, root / row["variant"])
                self.assertNotIn("--reference-rom", flags)
            result = subprocess.run([*command, "--no-observe"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("without overrides", result.stderr)
            result = subprocess.run(command[:-1], capture_output=True, text=True,
                                    env=dict(os.environ, T64_Q4W_EVENTS="1"))
            self.assertEqual(result.returncode, 2)
            self.assertIn("linked guest and placement without overrides", result.stderr)
            for target, key, replacement, message in (
                (context, "position", 3, "workload or common schedule changed"),
                (rows[0], "plan", "0" * 64, "plan or link changed"),
                (rows[0], "symbols", "0" * 64, "plan or link changed"),
                (rows[0], "rom", "stale", "invalid measurement identity"),
            ):
                value = target[key]
                target[key] = replacement
                table.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, message):
                    m.select_linked_bundle(table, objective="decode")
                target[key] = value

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

    def test_only_comparable_heads_can_change_the_scout(self):
        context = dict(self.context, observed=True, symbols="stock")
        reference = dict(self.slow, sd_profile="ordinary")
        other = dict(self.fast, decisions=3, decode_ticks=45, paired_rom=self.slow["rom"],
                     head_strip="scheduled", q4s_backing="q", ring_issue="serial")
        def proposal(ctx=context, **change):
            tables = [dict(context=dict(ctx, symbols="shifted"), programs=[dict(other, **change)])]
            self.assertFalse(m.compatible(tables, context)["programs"])
            return m.head_proposal(tables, context, reference)
        self.assertEqual(proposal(), "scheduled")
        self.assertEqual(proposal(decode_ticks=61), "stock")
        self.assertEqual(proposal(ctx=dict(context, observed=False)), "stock")
        self.assertEqual(proposal(ctx=dict(context, sd_profile="step5r2-phase4")), "stock")
        for change in (dict(paired_rom="other"), dict(decisions=4), dict(ring_issue="lookahead"),
                       dict(q4s_backing="qi")):
            self.assertEqual(proposal(**change), "stock")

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
        links = [root/spec["observed_link"], *(root/p for p in spec["observed_alternatives"])]
        link = m.choose_link(links, tables, spec["options"], observed=bundle["observe"], split_cache=False)
        context = m.context(link, spec["options"], bundle["observe"], False)
        winner = m.select(m.compatible(tables, context), context=context, forced=False)
        self.assertEqual(winner["rom"], bundle["reference_rom"])
        files = {k: root/v for k, v in bundle["inputs"].items()}
        self.assertEqual(winner["plan"], m.exported_plan(files))
        self.assertEqual(link, files["imem-plan"].parent / "link.nm")
        self.assertEqual(winner["head_strip"], json.loads(files["imem-plan"].read_text())["strip_backing"])
        # The shorter b18 control and the ordinary clock still use the original geometry.
        stock = json.loads((root/"b18.json").read_text())
        stock_files = {k: root/v for k, v in stock["inputs"].items()}
        record = next(p for t in tables for p in t["programs"] if p["rom"] == stock["reference_rom"])
        self.assertEqual(record["plan"], m.exported_plan(stock_files))
        self.assertLess(m.rank(winner), m.rank(record))
        self.assertLess(record["total_ticks"], winner["total_ticks"])
        for override in (dict(sd_profile="ordinary"), dict(ring_issue="serial"), dict(q4s_backing="q")):
            self.assertEqual(m.choose_link(links[::-1], tables, dict(spec["options"], **override),
                                           observed=True, split_cache=False), links[0])
        self.assertEqual(m.choose_link(links, tables, spec["options"], observed=False, split_cache=False),
                         links[0])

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
