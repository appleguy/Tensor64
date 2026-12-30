"""Exercise the explicit linked credit selector through the build entry."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import planner_build


class CreditBundleEntryTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("T64_Q4_PAIR"), "optional linked credit fixtures")
    def test_explicit_q6_pair_and_scout_forward_envelope(self):
        root = Path(os.environ['T64_Q4_PAIR']).resolve()
        manifest = root/'queue8-20261230/credit-bundles-synthetic-eight.json'
        if not manifest.is_file():
            self.skipTest('saved linked credit manifest unavailable')
        original = Path.read_text
        spec = json.loads(original(manifest))
        def with_mode(path, *args, **kwargs):
            if path.resolve() == manifest.resolve():
                return json.dumps(dict(spec, guest_mode='q6-down-pair'))
            return original(path, *args, **kwargs)
        with patch.object(Path, 'read_text', with_mode), \
                patch.object(sys, 'argv', ['planner_build.py', '--credit-bundles', str(manifest),
                    '--scout', str(root/'unused-q6d-scout.nm'), '--output',
                    '/Volumes/NVM/T64-build/no-link-test']), \
                patch('planner_build.subprocess.call', return_value=0) as build, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(planner_build.main(), 0)
            self.assertEqual(json.loads(output.getvalue().splitlines()[0])['credit_selection']['guest_mode'],
                             'q6-down-pair')
            command = build.call_args.args[0]
            self.assertIn('--queue-envelope', command)
            self.assertIn('--mixed-link-scout', command)
            self.assertIn('--scout-map', command)
            self.assertNotIn('--scout-handoffs', command)
            self.assertEqual(build.call_args.kwargs['env']['T64_Q6D_PAIR'], '1')
        def bad_mode(path, *args, **kwargs):
            if path.resolve() == manifest.resolve():
                return json.dumps(dict(spec, guest_mode='other'))
            return original(path, *args, **kwargs)
        with patch.object(Path, 'read_text', bad_mode), self.assertRaises(ValueError):
            planner_build.select_credit_bundle(manifest)
        with patch.object(sys, 'argv', ['planner_build.py', '--credit-bundles', str(manifest),
                '--scout', str(root/'unused-q6d-scout.nm')]), \
                patch.dict(os.environ, {'T64_SCOUT_PAGES':'some-pages.json'}), \
                contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            planner_build.main()
        self.assertIn('T64_SCOUT_PAGES is incompatible', error.getvalue())
        with patch.object(sys, 'argv', ['planner_build.py', '--credit-bundles', str(manifest),
                '--scout', str(root/'unused-q6d-scout.nm')]), \
                patch.dict(os.environ, {'T64_SCOUT_OUTPUT':'1'}), \
                contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            planner_build.main()
        self.assertIn('T64_SCOUT_OUTPUT is incompatible', error.getvalue())

    @unittest.skipUnless(os.getenv("T64_Q4_PAIR"), "optional linked credit fixtures")
    def test_both_winners_reach_the_guest_emitter(self):
        from joint_placement_v8 import load as load_placement
        from joint_ring_v8 import lower_pages
        from joint_queue_v8 import apply as apply_queue
        from joint_whole_schedule import expert_document
        from mixed_issue_v8 import load as mixed_load
        from joint_precision_v8 import actions_from

        root = Path(os.environ["T64_Q4_PAIR"]).resolve()
        manifests = [root/f"queue8-20261230/credit-bundles-synthetic-{n}.json"
                     for n in ("four","eight")]
        if any(not p.is_file() for p in manifests):
            self.skipTest("saved linked credit manifests unavailable")
        for depth,manifest in zip((4,8),manifests,strict=True):
            with self.subTest(depth=depth), patch.object(sys,"argv",["planner_build.py",
                    "--credit-bundles",str(manifest),"--output","/Volumes/NVM/T64-build/no-link-test"]), \
                    patch.dict(os.environ,{"T64_Q6D_PAIR":"1"}), \
                    patch("planner_build.subprocess.call",return_value=0) as build, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(planner_build.main(),0)
                summary = json.loads(output.getvalue().splitlines()[0])
                self.assertEqual(summary["credit_selection"]["depth"],depth)
                command = build.call_args.args[0]
                self.assertNotIn("T64_Q6D_PAIR",build.call_args.kwargs["env"])
                self.assertEqual(command[command.index("--queue-envelope")+1],
                                 str((root/"queue-guest-20261230/paired/eight-final/whole-schedule.json").resolve()))
                schedule_path = Path(command[command.index("--whole-schedule")+1])
                mixed_path = Path(command[command.index("--mixed-issue-plan")+1])
                description_path = Path(command[command.index("--model-description")+1])
                placement_path = Path(command[command.index("--placement")+1])
                schedule = json.loads(schedule_path.read_text())
                mixed = json.loads(mixed_path.read_text())
                description = json.loads(description_path.read_text())
                placement = load_placement(placement_path,description=description)
                controller = (Path(__file__).parent.parent/"tinybrain/v8_image_c_roll.h").read_text()
                envelope = json.loads(Path(command[command.index("--queue-envelope")+1]).read_text())
                lowered,pages,_ = lower_pages(controller,placement,envelope["rolling_pages"],
                                               **schedule["rolling_domain"])
                self.assertTrue(lowered.startswith("#define V8R_CREDITS 8u\n"))
                self.assertEqual(len(schedule["rolling_pages"]),depth)
                here = Path(__file__).parent
                linked = (lowered + "\n#define JVR_CREDIT 8u\n" +
                          (here/"joint_prefix_v8.inc").read_text() +
                          (here/"joint_session_v8.inc").read_text())
                source = apply_queue(Path("native.c"),linked,credits=depth)
                self.assertIn(f"static const volatile unsigned char v8r_active={depth}u;",source)
                self.assertIn("#define JVR_CREDIT v8r_active",source)
                doc = expert_document(schedule,mixed,description,pages)
                token = SimpleNamespace(layout=tuple(map(tuple,schedule["layout"])),memory=object())
                binding = mixed_load(doc,description,token,"selected",mixed["q4s_mask"],credits=depth)
                table = re.search(r"mx_bypass_roll\[\] = \{\s*\{(mx_bypass_rows_\d+),",binding.bypass)
                self.assertIsNotNone(table)
                emitted = actions_from(binding.bypass,table.group(1))
                expected = next(g["actions"] for g in schedule["groups"] if g["id"] == "experts.0.bypass")
                self.assertEqual([list(row) for row in emitted],expected)

    @unittest.skipUnless(os.getenv("T64_Q4_PAIR"), "optional linked credit fixtures")
    def test_entry_rejects_incompatible_session_and_split(self):
        import joint_session_v8
        root = Path(os.environ["T64_Q4_PAIR"]).resolve()
        manifest = root/"queue8-20261230/credit-bundles-synthetic-eight.json"
        if not manifest.is_file():
            self.skipTest("saved linked credit manifest unavailable")
        original = joint_session_v8.load
        def wrong_session(path, description):
            value = dict(original(path,description))
            value["credits"] = 1
            return value
        with patch("joint_session_v8.load",side_effect=wrong_session), self.assertRaises(ValueError):
            planner_build.select_credit_bundle(manifest)
        original_read = Path.read_bytes
        def changed_split(path):
            data = original_read(path)
            if "paired/eight-final/split-schedule.json" in str(path):
                return data+b" "
            return data
        with patch.object(Path,"read_bytes",changed_split), self.assertRaises(ValueError):
            planner_build.select_credit_bundle(manifest)
        saved_spec = json.loads(manifest.read_text())
        original_text = Path.read_text
        for label,candidate,error in (
                ("unavailable","missing/bundle.json",OSError),
                ("different link","../queue-guest-20261230/four-final/bundle.json",ValueError)):
            altered = dict(saved_spec,bundles=[candidate,*saved_spec["bundles"][1:]])
            def read_text(path,*args,**kwargs):
                if path.resolve() == manifest.resolve():
                    return json.dumps(altered)
                return original_text(path,*args,**kwargs)
            with self.subTest(label=label), patch.object(Path,"read_text",read_text), \
                    self.assertRaises(error):
                planner_build.select_credit_bundle(manifest)
        for option,value in (("--workload","other"),("--binding","other"),
                             ("--route-cpu","stock")):
            with self.subTest(option=option), patch.object(sys,"argv",["planner_build.py",
                    "--credit-bundles",str(manifest),"--check",option,value]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                planner_build.main()


if __name__ == "__main__":
    unittest.main()
