"""Host-only coverage for the serial evidence → overlap experiment boundary."""
import json
import tempfile
import unittest
from pathlib import Path

import planner_build as driver
import planner_calibration_probe as calibration
import planner_unpriced as producer
import planner_workload_binding as registry


class CalibrationProbe(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir="/Volumes/sNVM/agent-work")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.workload, service, _ = registry.PARTIAL[0]
        self.service = registry.read(service)
        self.probe = registry.calibration_probe(self.workload)

    def test_changed_workload_stays_unregistered(self):
        source = registry.read(self.workload)
        for change in (dict(cap=source["cap"]+1), dict(prompt=source["prompt"][::-1])):
            changed = self.root/"other.json"
            changed.write_text(json.dumps(dict(source, **change)))
            self.assertIsNone(registry.calibration_probe(changed))
            with self.assertRaisesRegex(ValueError, "workload"):
                producer.produce(changed, self.root/next(iter(change)), probe=self.probe)

    def test_no_exposure_or_wrong_model_blocks_the_probe(self):
        info = driver.workload_info(self.workload)
        model = self.service["model"]
        with self.assertRaisesRegex(ValueError, "deployment"):
            calibration.select(self.service, info, dict(model, identity="different image"))
        phase = self.service["phases"][2]
        for terms, key in ((phase["expert_bypass"], "sd_ticks"), (phase["operators"]["head"], "pi"),
                           (phase["operators"]["gate"], "outside_reader")):
            old, terms[key] = terms[key], 0
            with self.assertRaisesRegex(ValueError, "opportunities"):
                calibration.select(self.service, info, model)
            terms[key] = old

    def test_scout_and_bound_change_only_two_prefixes(self):
        def project(bundle):
            doc = registry.read(bundle)
            data = {key:registry.read(bundle.parent/doc["inputs"][key]) for key in
                    ("placement", "token-waves", "whole-schedule", "cold-schedule", "split-schedule")}
            summary, flags = driver.options(bundle)
            return data, summary, flags

        baseline, _, flags = project(producer.produce(self.workload, self.root/"serial"))
        self.assertNotIn("--observe-transition", flags)
        for name, link in (("scout", None), ("bound", producer.DEPLOYMENT/"kernel-seed.nm")):
            bundle = producer.produce(self.workload, self.root/name, link=link, probe=self.probe)
            data, summary, flags = project(bundle)
            self.assertEqual(summary["status"], "UNPRICED")
            self.assertEqual(summary["status_scope"], calibration.LABEL)
            self.assertEqual(flags[flags.index("--observe-ranks")+1], "--observe-transition")
            binding = registry.read(bundle.parent/"binding.json")
            self.assertEqual(binding["probe"]["unknown"], self.service["unknown"])
            self.assertFalse(binding["probe"]["priced"])
            stale = dict(registry.read(bundle), binding="../serial/binding.json")
            with self.assertRaisesRegex(ValueError, "probe evidence"):
                driver.options(bundle, config=stale)
            for key in ("cold-schedule", "split-schedule"):
                self.assertEqual(data[key], baseline[key])
            waves = data["token-waves"]["waves"]
            self.assertEqual(waves[:-1], baseline["token-waves"]["waves"][:-1])
            self.assertEqual(waves[-1]["actions"][:8], [
                [0,"PI_ISSUE",0,0], [0,"PI_JOIN_RESTORE",0,0], [1,"PI_ISSUE",0,1],
                [0,"USE",0,0], [0,"RELEASE",0,0], [1,"PI_JOIN_RESTORE",0,1],
                [1,"USE",0,1], [1,"RELEASE",0,1]])
            self.assertEqual(waves[-1]["actions"][8:], baseline["token-waves"]["waves"][-1]["actions"][8:])
            for group, old in zip(data["whole-schedule"]["groups"], baseline["whole-schedule"]["groups"], strict=True):
                if group["role"] != "bypass":
                    self.assertEqual(group, old)
                    continue
                self.assertTrue(all(r["lba"] is None for r in group["requests"]))
                actions = old["actions"][:]
                actions.insert(1, actions.pop(6))
                self.assertEqual(group, dict(old, actions=actions))


# Author · active_runtime · Codex GPT-6 · session ID unavailable
