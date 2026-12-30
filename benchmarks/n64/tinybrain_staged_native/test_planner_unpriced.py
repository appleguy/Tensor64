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

    def test_structural_driver_scrubs_inherited_controls(self):
        process = MagicMock(returncode=0, stdout=[])
        process.__enter__.return_value = process
        with (patch.dict(os.environ, {"T64_STEP5_OFFSET": "7", "T64_SEARCH": "stale"}),
              patch.object(dev.subprocess, "Popen", return_value=process) as launch):
            dev.run_driver("--bundle", "x", structural=True)
        env = launch.call_args.kwargs["env"]
        self.assertNotIn("T64_SEARCH", env)
        self.assertNotIn("T64_STEP5_OFFSET", env)
        self.assertEqual(env["T64_Q6D_PAIR"], "1")
        self.assertEqual(env.get("PATH"), os.environ.get("PATH"))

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
