"""Ordinary entry routes unknown workloads to structural, unpriced emission."""
from pathlib import Path
import sys
import types
import os
import json
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, call, patch

import planner_development as dev
import planner_workload_binding as wb
from planner_workload_binding import B10, default_workload
from joint_prompt_v8 import Workload


class UnpricedEntry(unittest.TestCase):
    def test_exact_identity_and_invalid_input(self):
        with patch("planner_workload_binding.identity", return_value=default_workload()):
            self.assertEqual(wb.resolve(Path("b18"), Path("/work")), (None, None))
        for variant in (Workload(B10.name, B10.prompt[:-1] + (0,), B10.cap),
                        Workload(B10.name, B10.prompt, B10.cap + 1)):
            with patch("planner_workload_binding.identity", return_value=variant):
                with self.assertRaises(wb.MissingCalibration):
                    wb.resolve(Path("changed"), Path("/work"))
        source = Path(__file__).parent / "development/v6/b42-workload.json"
        with self.assertRaises(wb.MissingCalibration):
            wb.resolve(source, Path("/work"))
        callback = Mock(return_value=(source, Path("registered-binding")))
        with patch.dict(wb.CALIBRATIONS, {wb.identity(source): callback}):
            self.assertEqual(wb.resolve(source, Path("/work")), (source, Path("registered-binding")))
            callback.assert_called_once()
        with patch("planner_workload_binding.identity", side_effect=ValueError("invalid")):
            with self.assertRaisesRegex(ValueError, "invalid"):
                wb.resolve(Path("bad"), Path("/work"))

    def test_known_calibration_failure_does_not_fall_back(self):
        with (patch.object(Path, "mkdir"),
              patch("planner_workload_binding.resolve", side_effect=ValueError("bad calibration")),
              patch.object(dev, "unpriced") as structural):
            with self.assertRaisesRegex(ValueError, "bad calibration"):
                dev.main(["--workload", "input.json", "--plan-out", "/work/plan"])
            structural.assert_not_called()
        with (patch.object(Path, "mkdir"),
              patch("planner_workload_binding.resolve", side_effect=KeyError("binding")),
              patch.object(dev, "unpriced") as structural):
            with self.assertRaises(KeyError):
                dev.main(["--workload", "input.json", "--plan-out", "/work/plan"])
            structural.assert_not_called()

    def test_registration_changes_ordinary_entry(self):
        source = (Path(__file__).parent / "development/v6/b42-workload.json").resolve()
        resolver = Mock(return_value=(source, Path("binding.json")))
        with (patch.object(Path, "mkdir"), patch.object(dev, "unpriced") as structural,
              patch.object(dev, "run_driver") as driver, patch.object(dev, "save"),
              patch.object(dev, "finish")):
            dev.main(["--workload", str(source), "--plan-out", "/work/one"])
            structural.assert_called_once()
            with patch.dict(wb.CALIBRATIONS, {wb.identity(source): resolver}):
                dev.main(["--workload", str(source), "--plan-out", "/work/two"])
            self.assertEqual(structural.call_count, 1)
            driver.assert_called_once_with("--workload", source, "--binding", Path("binding.json"),
                                           T64_PLAN_OUT="/work/two/ordinary")

    def test_two_stage_sdk_assembly(self):
        root = Path("/work/plan")
        produce = Mock(side_effect=[root / "seed/bundle.json", root / "solve/bundle.json"])
        with (patch.dict(sys.modules, {"planner_unpriced": types.SimpleNamespace(produce=produce)}),
              patch("planner_workload_binding.calibration_probe", return_value=None),
              patch.object(dev, "run_driver", side_effect=[None, {"measurement_status": "unpriced"}]) as run,
              patch.object(dev, "save") as save):
            dev.unpriced(Path("input.json"), root, output=Path("rom"))
        self.assertEqual(produce.call_args_list, [call(Path("input.json").resolve(), root / "seed"),
                         call(Path("input.json").resolve(), root / "solve", link=root / "link.nm")])
        self.assertEqual(run.call_args_list, [
            call("--bundle", root / "seed/bundle.json", "--scout", root / "link.nm", structural=True),
            call("--bundle", root / "solve/bundle.json", "--final-map", root / "final.nm",
                 "--output", Path("rom"), structural=True)])
        save.assert_called_once_with(root / "sdk.json", {"measurement_status": "unpriced"})

    def test_partial_probe_applies_to_both_stages(self):
        root, source = Path("/work/partial"), Path("input.json").resolve()
        probe = object()
        produce = Mock(side_effect=[root / "seed/bundle.json", root / "solve/bundle.json"])
        with (patch.dict(sys.modules, {"planner_unpriced": types.SimpleNamespace(produce=produce)}),
              patch("planner_workload_binding.calibration_probe", return_value=probe) as lookup,
              patch.object(dev, "run_driver", side_effect=[None, {"measurement_status": "unpriced"}]) as run,
              patch.object(dev, "save")):
            dev.unpriced(source, root)
        lookup.assert_called_once_with(source)
        self.assertEqual(produce.call_args_list, [call(source, root / "seed", probe=probe),
                         call(source, root / "solve", link=root / "link.nm", probe=probe)])
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(item.kwargs == {"structural": True, "T64_OBSERVE_TRANSITION": "1"}
                            for item in run.call_args_list))

    def test_bad_partial_probe_does_not_fall_back(self):
        with (patch("planner_workload_binding.calibration_probe", side_effect=ValueError("bad probe")),
              patch.object(dev, "run_driver") as run):
            with self.assertRaisesRegex(ValueError, "bad probe"):
                dev.unpriced(Path("input.json"), Path("/work/partial"))
        run.assert_not_called()

    def test_structural_driver_scrubs_inherited_controls(self):
        process = MagicMock(returncode=0, stdout=[])
        process.__enter__.return_value = process
        with (patch.dict(os.environ, {"T64_STEP5_OFFSET": "7", "T64_SEARCH": "stale", "T64_OBSERVE_TRANSITION": "1"}),
              patch.object(dev.subprocess, "Popen", return_value=process) as launch):
            dev.run_driver("--bundle", "x", structural=True)
        env = launch.call_args.kwargs["env"]
        self.assertNotIn("T64_SEARCH", env)
        self.assertNotIn("T64_STEP5_OFFSET", env)
        self.assertNotIn("T64_OBSERVE_TRANSITION", env)
        self.assertEqual(env["T64_Q6D_PAIR"], "1")
        self.assertEqual(env.get("PATH"), os.environ.get("PATH"))
        with (patch.dict(os.environ, {"T64_OBSERVE_TRANSITION": "stale"}),
              patch.object(dev.subprocess, "Popen", return_value=process) as launch):
            dev.run_driver("--bundle", "x", structural=True, T64_OBSERVE_TRANSITION="1")
        self.assertEqual(launch.call_args.kwargs["env"]["T64_OBSERVE_TRANSITION"], "1")

    def test_real_producer_and_link_input_reader(self):
        import planner_build
        import planner_unpriced
        from planner_workload_binding import identity
        original = planner_unpriced.DEPLOYMENT / "b42-workload.json"
        doc = json.loads(original.read_text())
        with tempfile.TemporaryDirectory(dir="/Volumes/sNVM/agent-work") as folder:
            root = Path(folder)
            changed = root / "changed.json"
            changed.write_text(json.dumps(dict(doc, name="changed", prompt=doc["prompt"][:-1], cap=3)))
            results = []
            for index, workload in enumerate((original, changed)):
                bundle = planner_unpriced.produce(workload, root / str(index),
                                                  link=planner_unpriced.DEPLOYMENT / "kernel-seed.nm")
                summary, flags = planner_build.options(bundle)
                config = json.loads(bundle.read_text())
                self.assertEqual(summary["status"], "UNPRICED")
                self.assertEqual(config["workload_info"], planner_build.workload_info(workload))
                self.assertEqual(identity((bundle.parent / config["workload"]).resolve()), identity(workload))
                self.assertIn("--observe-ranks", flags)
                self.assertEqual(flags[flags.index("--workload") + 1], str(workload.resolve()))
                self.assertNotIn("--reference-rom", flags)
                self.assertNotIn("--measured-bundles", flags)
                for value in config["inputs"].values():
                    self.assertNotIn("/timed/", value)
                    self.assertNotIn("SCORE", value.upper())
                whole = json.loads((bundle.parent / config["inputs"]["whole-schedule"]).read_text())
                self.assertTrue(whole["groups"])
                self.assertTrue(any(group.get("actions") for group in whole["groups"]))
                choices = json.loads((bundle.parent / config["inputs"]["kernel-choices"]).read_text())
                self.assertIsNone(choices["router_masks"])
                self.assertIsNone(choices["ap"])
                self.assertNotIn("warm_router", choices)
                results.append(config["workload_info"])
            self.assertNotEqual(results[0]["prompt_id"], results[1]["prompt_id"])
            self.assertNotEqual(results[0]["position"], results[1]["position"])
            self.assertNotEqual(results[0]["cap"], results[1]["cap"])

    def test_real_partial_and_unknown_through_entry(self):
        import planner_build
        import planner_unpriced
        source = planner_unpriced.DEPLOYMENT / "b42-workload.json"
        with tempfile.TemporaryDirectory(dir="/Volumes/sNVM/agent-work") as folder:
            root = Path(folder)
            changed = root / "changed.json"
            doc = json.loads(source.read_text())
            changed.write_text(json.dumps(dict(doc, cap=doc["cap"] + 1)))
            for name, workload, expected in (("registered", source, True), ("unknown", changed, False)):
                case = root / name
                case.mkdir()
                observed = []
                def driver(*args, **env):
                    bundle = args[args.index("--bundle") + 1]
                    summary, flags = planner_build.options(bundle)
                    observed.append((summary, flags, env))
                    if "--scout" in args:
                        Path(args[args.index("--scout") + 1]).symlink_to(
                            planner_unpriced.DEPLOYMENT / "kernel-seed.nm")
                    return {"measurement_status": "unpriced"}
                with patch.object(dev, "run_driver", side_effect=driver):
                    dev.unpriced(workload, case)
                self.assertEqual(len(observed), 2)
                for summary, flags, env in observed:
                    self.assertEqual(summary["status"], "UNPRICED")
                    self.assertEqual("--observe-transition" in flags, expected)
                    self.assertEqual(env.get("T64_OBSERVE_TRANSITION") == "1", expected)
                    self.assertIn("--observe-ranks", flags)
