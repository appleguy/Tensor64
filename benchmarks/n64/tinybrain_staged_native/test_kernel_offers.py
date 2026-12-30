"""Mixed-v6 kernel offers at the ordinary planner entry, before optimization."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import joint_kernel_choices as sdk
import planner_build as entry
import planner_workload_binding as binding


CONFIG = entry.DEFAULT.with_name("tinybrain-search.json")
DEV = CONFIG.parent
B10 = DEV / "b10-workload.json"
B42 = DEV / "b42-workload.json"


def read(path):
    return json.loads(Path(path).read_text())


class AtProducer(Exception):
    """End the test after input binding, program sizing and offer expansion."""


class KernelOffers(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=os.environ.get("T64_TEST_DIR", Path(__file__).parent))
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.spec = read(CONFIG)
        self.kernel = self.spec["kernel_options"]
        self.image = read(DEV / self.spec["options"]["model_description"])["image"]
        self.session = read(DEV / self.spec["options"]["session_plan"])["selected"]
        self.queue = read(DEV / self.kernel["queue_envelope"])
        self.grants = self.queue["rolling_domain"]["grants"]

    def capture(self, workload=None, **binding_fields):
        work, bound = binding.resolve(workload, self.root)
        if binding_fields:
            # resolve generated this temporary binding from the real b10
            # calibration. Change only the offers under test, never the route.
            self.assertTrue(bound.is_relative_to(self.root.resolve()))
            bound.write_text(json.dumps(dict(read(bound), **binding_fields)))
        seen = {}

        def stop(*, inputs, options, **kwargs):
            self.assertEqual(inputs.description["image"], self.image)
            seen.update(options)
            raise AtProducer

        with patch.dict(os.environ), self.assertRaises(AtProducer):
            os.environ.pop("T64_STEP5_BANK", None)
            os.environ.pop("T64_STEP5_OFFSET", None)
            entry.produce(CONFIG, self.root / "plan", workload=work, binding=bound, producer=stop)
        return seen

    def select(self, workload, offers, grants, *, session=None):
        info = entry.workload_info(workload)
        return entry.select_kernel_offers(
            info=info, binding_doc=dict(workload_info=info, kernel_offers=offers, kernel_grants=grants),
            binding_dir=self.root, kernel=self.kernel, incumbent=self.spec["kernel_incumbent"],
            image=self.image, session=self.session if session is None else session,
            resolve=lambda name: (DEV / name).resolve())

    def offer(self, workload, grant, **kwargs):
        return dict(workload_info=entry.workload_info(workload), image=self.image, grant=grant, **kwargs)

    def test_b18_default_reaches_producer_with_all_offers(self):
        options = self.capture()
        kernel = options["kernel_options"]
        self.assertEqual((kernel["prompt"], kernel["steps"]), (23, 3))
        self.assertEqual(read(options["imem_plan"])["v_kernel"], "v-a12-paired-fold")
        self.assertEqual(options["dense_incumbent"], self.spec["kernel_incumbent"]["dense_incumbent"])
        self.assertEqual(read(kernel["queue_envelope"]), self.queue)
        self.assertEqual(kernel["v_arena"], self.kernel["v_arena"])
        self.assertTrue(read(kernel["v_prices"])["fitted"]["candidates"])
        self.assertEqual(set(read(kernel["v_evidence"])["schedules"]), {"base", "t4", "t5", "t4+t5"})
        self.assertTrue(read(kernel["ap_prices"])["rows"])
        self.assertTrue(read(kernel["router_prices"])["rows"])

    def test_b10_exact_router_and_queue_reach_producer(self):
        options = self.capture(B10)
        kernel = options["kernel_options"]
        self.assertEqual((kernel["prompt"], kernel["steps"]), (25, 11))
        self.assertEqual(read(options["imem_plan"])["v_kernel"], "v-a12-stock")
        self.assertEqual(options["sd_profile"], "step5r2-phase4")
        self.assertNotIn("dense_incumbent", options)
        self.assertEqual(read(kernel["queue_envelope"]), self.queue)
        self.assertEqual(kernel["router_grant"], [0x800cafc0, 0x800d81c0])
        self.assertEqual({r["rows"] for r in read(kernel["router_prices"])["rows"]}, {25})
        self.assertTrue({"v_prices", "v_evidence", "v_arena", "ap_prices", "ap_policy"}.isdisjoint(kernel))

    def test_b10_router_grant_mismatch_preserves_queue_in_real_bind(self):
        options = self.capture(B10, kernel_grants={"router": [0x80010000, 0x80020000]})
        kernel = options["kernel_options"]
        self.assertEqual(read(kernel["queue_envelope"]), self.queue)
        self.assertTrue({"router_prices", "router_grant", "router_confidence",
                         "ap_prices", "v_prices"}.isdisjoint(kernel))
        self.assertNotIn("dense_incumbent", options)

    def test_b42_partial_observation_has_no_priced_router(self):
        with self.assertRaises(binding.MissingCalibration):
            binding.resolve(B42, self.root)
        probe = binding.calibration_probe(B42)
        self.assertEqual(probe.workload_info, entry.workload_info(B42))
        self.assertEqual(probe.evidence["image"], self.image)
        self.assertFalse(probe.evidence["priced"])
        choice = self.select(B42, {}, {})
        self.assertEqual(set(choice["eligible"]), {"queue"})
        self.assertTrue(choice["keep"])
        self.assertEqual(read(choice["kernel"]["queue_envelope"]), self.queue)
        self.assertEqual(choice["incumbent"]["v_kernel"], "v-a12-stock")
        self.assertIsNone(choice["dense_incumbent"])
        self.assertTrue({"router_grant", "router_prices", "price_table", "schedule_table",
                         "v_arena", "ap_policy"}.isdisjoint(choice["kernel"]))

        stale = self.offer(B10, self.grants, queue_envelope=str(DEV / self.kernel["queue_envelope"]))
        empty = self.select(B42, {"queue": stale}, {"queue": self.grants})
        self.assertFalse(empty["keep"])
        self.assertIsNone(empty["kernel"])
        self.assertFalse(empty["eligible"])

    def test_queue_requires_coverage_of_every_guarded_page(self):
        queue = self.offer(B10, self.grants, queue_envelope=str(DEV / self.kernel["queue_envelope"]))
        result = self.select(B10, {"queue": queue}, {"queue": self.grants})
        self.assertEqual(set(result["eligible"]), {"router", "queue"})
        # The last page start still lies inside this grant. Its payload end
        # fits exactly but the trailing guard has no remaining space.
        short = [[self.queue["rolling_pages"][0]-4, self.queue["rolling_pages"][3]+28672],
                 self.grants[0]]
        for grant in (short, self.grants[0], None):
            with self.subTest(grant=grant):
                result = self.select(B10, {"queue": dict(queue, grant=grant)}, {"queue": grant})
                self.assertNotIn("queue", result["eligible"])
                self.assertNotIn("queue_envelope", result["kernel"] or {})

    def test_independent_dense_offer_and_stale_identity(self):
        grant = [0x800a2f00, 0x800b2f00]
        dense = dict(offset=1792, early=True, margin_ticks=0, rom="a"*64)
        offer = self.offer(B10, grant, dense_incumbent=dense)
        result = self.select(B10, {"dense": offer}, {"dense": grant})
        self.assertEqual(result["dense_incumbent"], dict(dense, grant=grant))
        from planner_producer import _dense_timing
        from types import SimpleNamespace
        arena = {"jp_landing_arena": (grant[0] - dense["offset"], grant[1])}
        windows = ((0x80300000, 0x80310000), tuple(grant))
        inputs = SimpleNamespace(timing=lambda _: None)
        def timing(span):
            candidate = self.select(B10, {"dense": dict(offer, grant=span)}, {"dense": span})
            return _dense_timing(inputs, arena, [(0, windows)], candidate["dense_incumbent"])
        self.assertEqual(timing(grant)[0]["windows"], windows)
        for short in ([grant[0], grant[1]-1], [grant[0]+1, grant[1]+1]):
            self.assertEqual(timing(short), (None, "second landing outside dense grant"))
        for change in (dict(workload_info=dict(offer["workload_info"], prompt_id="other")),
                       dict(image="0"*64), dict(grant=None), dict(dense_incumbent=dict(dense, early=1))):
            with self.subTest(change=change):
                stale = self.select(B10, {"dense": dict(offer, **change)}, {"dense": grant})
                self.assertEqual(set(stale["eligible"]), {"queue", "router"})
                self.assertIsNone(stale["dense_incumbent"])

    def test_activation_requires_a_matched_router_and_four_credits(self):
        grant = [0x800cafc0, 0x800d81c0]
        ticks = dict(kernel_ticks=100, sd_ticks=0, pi_ticks=0, other_ticks=0)
        site = dict(phase=1, layer=0, role="q", calls=25, cpu=ticks, rsp=ticks)
        prices = dict(prompt=25, steps=11, clock_hz=46875000, rows=[site])
        path = self.root / "prep.json"
        path.write_text(json.dumps(prices))
        offers = {"activation": self.offer(B10, grant, ap_prices=path.name)}
        grants = {"activation": grant}
        accepted = self.select(B10, offers, grants)
        self.assertEqual(accepted["kernel"]["ap_prices"], str(path.resolve()))
        for invalid in (self.select(B10, offers, dict(grants, router=[0x80010000, 0x80020000])),
                        self.select(B10, offers, grants, session=dict(self.session, credits=8))):
            self.assertNotIn("activation", invalid["eligible"])
            self.assertNotIn("ap_prices", invalid["kernel"] or {})
        for change in (dict(steps=10), dict(clock_hz=1), dict(rows=[{"phase": 1}])):
            with self.subTest(change=change):
                path.write_text(json.dumps(dict(prices, **change)))
                rejected = self.select(B10, offers, grants)
                self.assertEqual(set(rejected["eligible"]), {"queue", "router"})

    def test_b18_fold_tables_cannot_be_relabelled_as_b10(self):
        baseline = self.capture()["kernel_options"]
        grant = baseline["v_arena"]
        value = self.offer(B10, grant, v_arena=grant, v_kernel="v-a12-paired-fold",
                           v_prices=baseline["v_prices"], v_evidence=baseline["v_evidence"])
        result = self.select(B10, {"value": value}, {"value": grant})
        self.assertEqual(set(result["eligible"]), {"queue", "router"})
        self.assertEqual(result["incumbent"]["v_kernel"], "v-a12-stock")
        self.assertTrue({"v_kernel", "v_arena", "v_evidence", "v_prices"}.isdisjoint(result["kernel"]))

    def capture_inline(self, workload=None, **fields):
        original = Path.read_text

        def read_config(path, *args, **kwargs):
            if path == CONFIG.resolve():
                return json.dumps(self.spec)
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", read_config):
            return self.capture(workload, **fields)

    def test_b10_inline_q6h_survives_expand_without_router_prices(self):
        self.kernel["q6h"] = {"live": [[768, 800]]}
        opts = self.capture_inline(B10, kernel_grants={"router": []})["kernel_options"]
        self.assertEqual(opts["q6h"], self.kernel["q6h"])
        self.assertTrue({"router_prices", "ap_prices", "v_prices"}.isdisjoint(opts))

    def test_zero_eligible_alternate_keeps_ordinary_inputs(self):
        before = self.select(B10, {}, {"queue": []})
        with TemporaryDirectory(dir=self.root) as directory, patch.object(self, "root", Path(directory)):
            baseline = self.capture(B10, kernel_grants={"queue": []})
            ordinary = read(baseline["imem_plan"])
        self.kernel["q6h"] = {"live": []}
        self.assertEqual(self.select(B10, {}, {"queue": []}), before)
        opts = self.capture_inline(B10, kernel_grants={"queue": []})
        self.assertTrue({"kernel_options", "dense_incumbent", "ring_issue", "q4s_backing"}.isdisjoint(opts))
        self.assertEqual(opts["sd_profile"], baseline["sd_profile"])
        self.assertEqual(read(opts["imem_plan"]), ordinary)

    def test_standalone_does_not_require_unrelated_prices_or_mutate_unpriced_input(self):
        self.spec["kernel_options"] = {"q6h": {"live": []}}
        self.assertFalse(entry.kernel_inputs_available(CONFIG, self.spec))
        opts = self.capture_inline()
        self.assertNotIn("kernel_options", opts)
        with patch.object(Path, "write_text") as write:
            sdk.standalone_q6h(entry.DEFAULT, {"live": []}, None, {})
            write.assert_not_called()
            with self.assertRaises(ValueError):
                sdk.standalone_q6h(entry.DEFAULT, {"live": False}, None, {})

    def test_q6h_sdk_sizing_and_binding_without_router(self):
        plan = dict(epochs=[5, 7])
        control = Mock()
        args = SimpleNamespace(mixed_link_scout=True, mixed_issue_plan=self.root/"mixed.json",
                               imem_plan=self.root/"imem.json")
        with patch.dict(sys.modules, q6h_control=control), patch.object(sys, "path", sys.path[:]):
            adapt, verify = sdk.q6h_pass(args, plan, {}, {})
            self.assertIsNone(verify)
            adapt("unit", "text")
            control.apply.assert_called_once_with("unit", "text", plan=plan)
            control.rebind.assert_not_called()
            args.mixed_link_scout = False
            args.imem_plan.write_text('{"program":{"epochs":[]}}')
            (self.root/"link.nm").write_text("shifted")
            mixed = dict(linked="link.nm")
            _, verify = sdk.q6h_pass(args, plan, {}, mixed)
            check = dict(description={}, program=dict(epochs=[]))
            control.rebind.assert_called_once_with(plan, **check, nm="shifted", final=False)
            control.rebind.side_effect = ValueError("controller missing")
            with self.assertRaisesRegex(ValueError, "controller missing"):
                verify("final")
            self.assertEqual(control.rebind.call_args, call(plan, **check, nm="final", final=True))
            with self.assertRaisesRegex(ValueError, "controller missing"):
                sdk.q6h_pass(args, plan, {}, mixed)

    def test_planned_q6h_excludes_observer_controller(self):
        path = self.root/"choices.json"
        path.write_text('{"q6h":{"epochs":[5]}}')
        for q6h, op6 in (("resident", False), ("ordinary", False), (None, True)):
            with self.assertRaisesRegex(ValueError, "planned Q6H"):
                sdk.configure(SimpleNamespace(kernel_choices=path, q6h_observe=q6h, op6_observe=op6))


if __name__ == "__main__":
    unittest.main()
