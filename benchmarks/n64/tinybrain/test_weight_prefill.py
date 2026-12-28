"""Prompt accounting for a single mixed-layout continuation."""
import unittest

from weight_pair import sweep_inputs


class PrefillTests(unittest.TestCase):
    paths = {"Q8": "control", "V8": "primary", "VO8": "other"}

    def test_standard_sweep_keeps_reference_and_all_layouts(self):
        self.assertEqual(sweep_inputs(self.paths, ["V8", "VO8"], None),
                         (self.paths, ["--sweep", "control", "primary", "other"]))

    def test_one_cue_one_layout_no_control_replay(self):
        cue = "The answer is"
        paths, args = sweep_inputs(self.paths, ["V8"], cue)
        self.assertEqual(paths, {"V8": "primary"})
        self.assertEqual(args, ["--mixed-prefill", cue, "primary"])

    def test_missing_or_ambiguous_layout_and_empty_prefix(self):
        for layouts, cue in (([], "A"), (["V8", "VO8"], "A"), (["V8"], " "), (["V8"], "a\x00b")):
            with self.subTest(layouts=layouts, cue=cue), self.assertRaises(ValueError):
                sweep_inputs(self.paths, layouts, cue)


if __name__ == "__main__":
    unittest.main()
# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.51.6
