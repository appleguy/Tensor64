"""Host checks for the ordinary Make and fixed-schedule offer boundary."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import planner_development as dev


class Development(unittest.TestCase):
    def test_make_workload_or_explicit_control(self):
        def command(*flags):
            env = {k:v for k,v in os.environ.items() if not k.startswith(("T64_", "MAKE"))}
            return subprocess.check_output(["make", "-n", "-C", dev.driver.CORE, *flags],
                                           env=env, text=True)
        self.assertIn("planner_development.py", command())
        self.assertIn("--workload", command("T64_WORKLOAD=workload.json"))
        self.assertIn("--finish", command("finish", "T64_PLAN_OUT=cache"))
        self.assertIn("--reuse-offers", command("finish", "T64_PLAN_OUT=cache", "T64_REUSE_OFFERS=cache/offers"))
        self.assertNotIn("planner_development", command("T64_PLAN=control.json"))

    @patch.object(dev, "finish")
    @patch.object(dev, "save")
    @patch.object(dev, "run_driver")
    @patch.object(Path, "mkdir")
    def test_one_solve_and_finishing_an_existing_workload(self, mkdir, run, save, finish):
        root = Path("build").resolve()
        with patch("planner_workload_binding.resolve", return_value=("work.json", "binding.json")) as bind:
            dev.main(["--workload", "work.json", "--plan-out", str(root), "--output", "sdk"])
            bind.assert_called_once_with(Path("work.json"), root)
            run.assert_called_once_with("--workload", "work.json", "--binding", "binding.json",
                                        T64_PLAN_OUT=str(root/"ordinary"))
            finish.assert_called_once_with(root, output=Path("sdk"), final_map=None)
            dev.main(["--finish", "--plan-out", str(root)])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(bind.call_count, 1)
            self.assertTrue(finish.call_args.kwargs["resume"])

    def test_full_section_domain_includes_unmeasured_offsets(self):
        spec = dev.section_offer([dict(text_placement=dict(
            schema="b10-exec-down-v1", reservation=128, offset=i)) for i in (0,128)])
        self.assertEqual(spec["legal_offsets"], [0,32,64,96,128])
        with self.assertRaisesRegex(ValueError, "outside"):
            dev.section_offer([dict(text_placement=dict(
                schema="b10-exec-down-v1", reservation=128, offset=129))])

    def test_binding_uses_actual_landing_and_issue_vector(self):
        observed = dict(windows=[[1,2],[7,8]], issues=[True,False], early=True)
        moved = dict(observed, windows=[[1,2],[9,10]])
        crossed = dict(observed, issues=[False, True])
        self.assertEqual(dev.dense_index({"rows":[crossed,moved,observed]},observed),2)
        for other in ([crossed,moved], [observed,observed]):
            with self.assertRaises(ValueError):
                dev.dense_index({"rows":other}, observed)

    def test_handoff_specialization_only_for_requested_empty_controller(self):
        base, out = Path("ordinary"), Path("controller")
        absent = dict(warm_router=True, matrix_handoffs_present=False)
        with (patch.object(dev, "inputs", return_value={"whole-schedule":"whole"}),
              patch.object(dev, "read") as read, patch.object(dev, "save") as save,
              patch.object(Path, "mkdir"), patch.object(dev.rebind_link, "_emit") as emit):
            for row in (dict(warm_router=True), dict(absent, matrix_handoffs_present=True),
                        dict(absent, warm_router=False)):
                self.assertIs(dev.warm_controller(base,out,[row]), base)
            read.assert_not_called()
            read.return_value = {"groups":[1]}
            self.assertIs(dev.warm_controller(base,out,[absent]), base)
            for whole in (dict(matrix_handoffs=[[1]]), dict(matrix_handoffs=None),
                          dict(matrix_handoffs=[],matrix_output=True)):
                read.return_value = whole
                with self.assertRaisesRegex(ValueError, "live"):
                    dev.warm_controller(base,out,[absent])
            save.assert_not_called()
            read.side_effect = [dict(matrix_handoffs=[],groups=[1]), {}]
            self.assertIs(dev.warm_controller(base,out,[absent]), emit.return_value)
            save.assert_called_once_with(out/"whole-schedule.json", dict(groups=[1]))

    def test_fold_reservation_cannot_alias_a_landing_or_grow(self):
        from joint_imem_v8 import V_FOLD
        old = [0x80010000,0x80010400]
        live = [0x80020000,0x80030000]
        data = {"imem-plan":dict(v_kernel=V_FOLD,v_fold_table=old),
                "token-waves":dict(memory=dict(read_only_arena=old),layout=[live]),
                "precision-plan":dict(homes={"hp_second":live})}
        with (patch.object(dev,"inputs",return_value={k:k for k in data}),
              patch.object(dev,"read",side_effect=data.__getitem__)):
            for n in (1024,2048):
                arena = dict(interval=[live[0],live[0]+n], capacity=n, symbol="tb_pk_value_parts")
                with self.assertRaisesRegex(ValueError, "overlaps|resized"):
                    dev.reserve_fold(None,None,arena)

    def test_only_a_verified_static_linker_section_can_back_the_fold(self):
        nm = """80010000 00000400 r tb_pk_value_parts
80010400 D __CTOR_LIST__
80010420 D __data_start
800112f8 B __rom_end
800112f8 B __bss_start
8034c030 B __bss_end"""
        arena = [0x80010000,0x80010400]
        dev.verify_fold(arena, nm, [])
        for stale in (nm.replace("00000400","000003f0"), nm.replace("80010400","800103e0"),
                      nm.replace("__bss_end", "removed"), nm.replace("80010000","80010010"),
                      nm+"\n80010100 00000020 t occupied"):
            with self.subTest(stale=stale), self.assertRaises(ValueError):
                dev.verify_fold(arena, stale, [])

    def test_resume_rejects_an_unrelated_or_unpriced_ordinary_bundle(self):
        prior = Path("prior/offers/measured.json")
        row = dict(bundle="../ordinary/solve/bundle.json", variant="plain", text_placement=None)
        for original, name in (("other/ordinary/solve/bundle.json","plain"),
                               ("prior/ordinary/solve/bundle.json","other")):
            with (patch.object(dev, "read", return_value=dict(programs=[row],incumbent=name)),
                  self.assertRaisesRegex(ValueError,"current ordinary")):
                dev.reprice(prior, None, None, Path(original))

    @patch.object(dev.measurements, "linked_bundle_identity")
    def test_reuse_checks_generated_program_and_original_sdk_paths(self, identity):
        old, out = Path("old"), Path("fresh")
        prior = dict(bundle="warm.json", final_map="final.nm", sdk_outcome="sdk.json",
                     variant="offer", text_placement={"offset":16})
        generated = dict(prior, final_map="../old/final.nm", sdk_outcome="../old/sdk.json")
        with patch.object(dev, "read", return_value={"programs":[prior]}):
            identity.side_effect = ["historical", "changed"]
            with self.assertRaisesRegex(ValueError,"ordinary solve"):
                dev.checked_reuse(old,out,[dict(generated)])
            identity.side_effect = None
            for field in (dict(final_map="other.nm"), dict(text_placement={"offset":32})):
                with self.assertRaisesRegex(ValueError,"SDK recipe"):
                    dev.checked_reuse(old,out,[dict(generated, **field)])
            with self.assertRaises(ValueError):
                dev.checked_reuse(old,out,[])
            dev.checked_reuse(old,out,[generated])
            self.assertEqual(generated["bundle"], "../old/warm.json")

    @patch.object(dev, "save")
    @patch.object(dev, "run_driver")
    @patch.object(dev, "workload")
    @patch.object(Path, "mkdir")
    def test_final_sdk_uses_ordinary_fallback_even_with_a_measured_incumbent(
            self, mkdir, workload, run, save):
        root = Path("generated")
        base = root / "ordinary/solve/bundle.json"
        workload.return_value.name = "fixture"
        with patch.object(dev, "bind_offers", return_value=(Path("measured.json"), {})):
            dev.finish(root, output=Path("sdk"))
            self.assertEqual(run.call_args.args[:6], ("--measured-bundles", Path("measured.json"),
                "--objective", "answer", "--ordinary-fallback", base))
        with patch.object(dev, "bind_offers", side_effect=ValueError("changed layout")):
            dev.finish(root)
            self.assertEqual(run.call_args.args[:4], ("--bundle", base, "--fallback-reason",
                                                       "changed layout"))
        with patch.object(dev, "bind_offers") as bind:
            dev.finish(root, resume=True, reuse=Path("another/plan/offers"))
            bind.assert_not_called()
            self.assertEqual(run.call_args.args[:3], ("--bundle", base, "--fallback-reason"))
