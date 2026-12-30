"""Host checks for the optional, non-deploying BSS finish boundary."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import unittest
from unittest.mock import Mock, patch

import planner_bss_finish as bss
import planner_development as dev
from joint_prompt_v8 import Workload
from plan_measurements import _identity


class BssFinish(unittest.TestCase):
    def test_binding_and_rejections(self):
        root = Path("/work/plan")
        manifest, base, bundle = root / "offers/measured.json", root / "base.json", root / "offers/section/warm.json"
        work = Workload("b42", (1, 2), 2)
        seal = _identity(dict(name=work.name, prompt=list(work.prompt), cap=work.cap))
        payload = {"schema": "tinybrain-development-v1"}
        action = _identity(payload)
        section = {"schema": "section-slot-v1", "offset": 64}
        docs = {manifest: {"programs": [{"bundle": "section/warm.json", "text_placement": section},
                                         {"bundle": "section/warm.json", "text_placement": {"schema": "section-slot-v1", "offset": 32}}]}, bundle: payload}
        request = dict(bundle=bundle, workload="b42:recorded", workload_identity=seal,
                       action=action, section_slot=section, slot={}, rows={})
        bind = Mock(return_value={"selected": None, "destination": None, "sdk_extra_argv": []})
        def load(path):
            return docs[path]
        result = bss.explore(manifest, base, request, read=load, workload=lambda _: work, bind=bind)
        self.assertIn("not a deployment", result["classification"])
        self.assertTrue(bind.call_args.kwargs["explore"])
        slot = dict(row_base=1000, offset=72)
        destination = dict(slot=slot, address=1072, rom="/existing/image", rom_pin="pin")
        bind.return_value = dict(selected=slot, destination=destination,
                                 sdk_extra_argv=["--data-slot", json.dumps(slot)])
        result = bss.explore(manifest, base, request, read=load, workload=lambda _: work, bind=bind)
        self.assertEqual(result["destination"], destination)
        for broken in (dict(bind.return_value, destination=None),
                       dict(bind.return_value, sdk_extra_argv=["--data-slot", "{}"]),
                       dict(selected=None, destination=destination, sdk_extra_argv=[])):
            bind.return_value = broken
            with self.assertRaises(ValueError):
                bss.explore(manifest, base, request, read=load, workload=lambda _: work, bind=bind)
        bind.reset_mock()
        for wrong in (dict(request, bundle=root / "other.json"), dict(request, workload_identity="stale"),
                      dict(request, section_slot={"schema": "section-slot-v1", "offset": 96}),
                      dict(request, action="stale")):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                bss.explore(manifest, base, wrong, read=load, workload=lambda _: work, bind=bind)
        with self.assertRaisesRegex(ValueError, "full ordinary workload"):
            bss.explore(manifest, base, request, read=load,
                        workload=lambda path: work if path == base else Workload("b42", (1, 2), 3), bind=bind)
        bind.assert_not_called()

    def test_finish_keeps_one_normal_link_and_separate_result(self):
        root = Path("/work/plan")
        result = {"classification": "modeled exploration; not a deployment selection"}
        with (patch.object(Path, "mkdir"), patch.object(dev, "workload", return_value=Workload("b42", (1,), 1)),
              patch.object(Path, "is_file", return_value=False),
              patch.object(dev, "bind_offers", return_value=(root / "offers/measured.json", {})),
              patch.object(dev, "run_driver", return_value={"measurement_status": "unpriced"}) as run,
              patch.object(dev, "save") as save, patch.object(bss, "explore", return_value=result) as explore):
            self.assertEqual(dev.finish(root, exploration={"example": True}), result)
        self.assertEqual(run.call_count, 1)
        self.assertNotIn("--data-slot", run.call_args.args)
        explore.assert_called_once()
        self.assertEqual(save.call_args.args, (root / "bss-exploration.json", result))

    @unittest.skipUnless(os.environ.get("T64_BSS_FIXTURE"), "external linked RH fixture not supplied")
    def test_existing_rh_finish_without_sdk(self):
        import bss_linked_selection
        import joint_guest_build
        path = Path(os.environ["T64_BSS_FIXTURE"]).resolve()
        spec = importlib.util.spec_from_file_location("bss_rh_fixture", path)
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        slot, rows, kwargs = fixture.fixture()
        root = kwargs["bundle"].parents[2]
        manifest = root / "offers/measured.json"
        receipt = dev.read(root / "sdk.json")
        current = dev.workload(root / "ordinary/solve/bundle.json")
        identity = _identity(dict(name=current.name, prompt=list(current.prompt), cap=current.cap))
        request = dict(kwargs, slot=slot, rows=rows, workload_identity=identity)
        default = bss_linked_selection.bind(slot, rows, **kwargs)
        self.assertIsNone(default["selected"])
        self.assertEqual(default["sdk_extra_argv"], [])
        with (patch.object(Path, "mkdir"),
              patch.object(dev, "bind_offers", return_value=(manifest, {})),
              patch.object(dev, "run_driver", return_value=receipt) as driver,
              patch.object(dev, "save") as save):
            result = dev.finish(root, resume=True, reuse=root / "offers", exploration=request)
        self.assertEqual(driver.call_count, 1)
        self.assertIn("--measured-bundles", driver.call_args.args)
        self.assertNotIn("--data-slot", driver.call_args.args)
        self.assertEqual(receipt["measurement_status"], "matched")
        self.assertEqual(result["destination"]["offer"], "rh108")
        self.assertTrue(Path(result["destination"]["rom"]).is_file())
        parser = argparse.ArgumentParser()
        joint_guest_build.options(parser)
        required = ["--abi", "unused", "--policy", "unused", "--template", "unused",
                    "--transport", "unused", "--producer-evidence", "unused",
                    "--down-policy", "unused", "--head-policy", "unused",
                    "--controller", "unused", "--actions", "unused", "--head-grants", "1"]
        parsed, remaining = parser.parse_known_args([*required, *result["sdk_extra_argv"]])
        self.assertFalse(remaining)
        self.assertEqual(parsed.data_slot, result["selected"])
        self.assertEqual(parsed.data_slot["offset"], 264)
        self.assertEqual(save.call_args.args[1], result)
