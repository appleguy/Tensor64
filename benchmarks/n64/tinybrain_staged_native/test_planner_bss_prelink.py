"""Bounded host checks for the explicit JV pre-link experiment."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import planner_bss_prelink as prelink
import planner_development as dev
from plan_measurements import _identity


@unittest.skipUnless(os.environ.get("T64_JV_FIXTURE"), "external linked JV fixture not supplied")
class ExistingJV(unittest.TestCase):
    def test_explicit_entry_and_rejections(self):
        spec = importlib.util.spec_from_file_location("jv_fixture", os.environ["T64_JV_FIXTURE"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        request = module.fixture()
        root = request["base"].parents[2]
        bundle, section, proposal = prelink.prepare(root, request, read=dev.read, workload=dev.workload)
        self.assertEqual(proposal["selected"]["offset"], 0)
        for key, value in (("action", "wrong"), ("workload_identity", "wrong"),
                           ("section_slot", dict(section, offset=0)), ("reference_rom", "wrong")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                prelink.prepare(root, dict(request, **{key: value}), read=dev.read, workload=dev.workload)
        slot = proposal["selected"]
        row = slot["row_base"]
        nm = (f"{row:08x} B __t64_data_lo\n{row+2048:08x} B __t64_data_hi\n"
              f"{row+2048:08x} B __bss_end\n{row+slot['offset']:08x} 00000090 b jv\n")
        with tempfile.TemporaryDirectory(dir="/Volumes/sNVM/agent-work") as folder:
            temp = Path(folder)
            payload = {k: str(v) if isinstance(v, Path) else v for k, v in request.items() if k != "workload"}
            input_path, final_map = temp / "proposal.json", temp / "final.nm"
            input_path.write_text(json.dumps(payload))
            saved = {}
            def driver(*args, **kwargs):
                self.assertEqual(args[args.index("--bundle")+1], bundle)
                self.assertEqual(saved[args[args.index("--data-slot")+1]], slot)
                self.assertEqual(saved[args[args.index("--section-slot")+1]], section)
                self.assertEqual(args[args.index("--final-map")+1], final_map)
                self.assertEqual(args[args.index("--output")+1], temp / "fresh")
                self.assertTrue(kwargs["structural"])
                final_map.write_text(nm)
                return dict(linked_rom="new-experiment", data_slot=slot, final_symbols=_identity(nm),
                            measurement_status="unpriced", timing_applicable=False, fallback=False,
                            output=str(temp / "fresh"), section_slot=section,
                            built=dict(bundle=str(bundle), rom="new-experiment", symbols=_identity(nm),
                                       offset=section["offset"]))
            with (patch.object(Path, "mkdir"), patch.object(dev, "save", side_effect=lambda path, doc: saved.update({path: doc})),
                  patch.object(dev, "run_driver", side_effect=driver) as run):
                result = dev.main(["--finish", "--plan-out", str(root), "--bss-prelink", str(input_path),
                                   "--output", str(temp / "fresh"), "--final-map", str(final_map)])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(result["confirmed_slot"], slot)
            self.assertIn("unpriced", result["classification"])
            valid = result["sdk"]
            for changes in ({"measurement_status": "matched"}, {"section_slot": dict(section, offset=0)},
                            {"built": dict(valid["built"], bundle="/wrong/bundle")},
                            {"output": "/wrong/output"}):
                final_map.unlink()
                def bad_driver(*args, **kwargs):
                    final_map.write_text(nm)
                    return dict(valid, **changes)
                with (patch.object(Path, "mkdir"), patch.object(dev, "save"),
                      patch.object(dev, "run_driver", side_effect=bad_driver),
                      self.assertRaisesRegex(ValueError, "SDK outcome")):
                    dev.bss_experiment(root, request, output=temp / "fresh", final_map=final_map)


if __name__ == "__main__":
    unittest.main()
