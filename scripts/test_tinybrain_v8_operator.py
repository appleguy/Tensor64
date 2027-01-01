"""Exercise the reviewed local runner without connecting to a device."""
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts import run_q8_mac as shared
from scripts import tinybrain_v8_operator as op


class PinnedTest(unittest.TestCase):
    def test_placement_isolated_from_working_registry(self):
        with patch.dict(shared.SOURCES, {"later": "scripts/not_at_this_revision.py"}):
            self.assertNotIn("later", op.loader.SOURCES)
            with patch.dict(sys.modules):
                exec(op.modules(), {})
                self.assertTrue(callable(sys.modules["tinybrain_v8_hw"].run_operator))
                self.assertEqual(vars(sys.modules["tinybrain_v8_stream"].NATIVE),
                                 vars(op.stream.NATIVE))

    def test_both_answers_and_idle_use_same_tree(self):
        expected = op.loader.program(op.REVISION)
        with patch.dict(os.environ, {"T64_SC64_RESERVATION_NAME": "synthetic"}, clear=True), \
             patch.object(op.loader, "program", return_value=expected) as program, \
             patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 3)) as call:
            for args in (["capture", "tinybrain-answer"], ["capture", "tinybrain-answer-fast"],
                         ["restore", "--after", "/capture.json"]):
                self.assertEqual(op.answer(args), 3)
                program.assert_called_with(op.REVISION)
                call.assert_called_with([*op.MAC, op.remote_command(args)], input=expected)
                self.assertIn(f"T64_SC64_LOCK_PATH={op.MAC_SC64_LOCK}", call.call_args.args[0][-1])

    def test_no_unreserved_or_mixed_invocation(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(subprocess, "run") as call:
            with self.assertRaises(RuntimeError):
                op.place_after_grant("/evidence")
            with self.assertRaises(RuntimeError):
                op.answer(["restore"])
            os.environ.update(T64_Q8_REVISION="HEAD", T64_SC64_RESERVATION_NAME="test")
            with self.assertRaises(ValueError):
                op.answer(["capture", "tinybrain-answer"])
            call.assert_not_called()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.282
