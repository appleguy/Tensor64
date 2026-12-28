"""Small host checks for the V-only sensitivity and fixed-history comparison."""
import subprocess
import unittest

import numpy as np

from v6_packet_parity import READER, build
from v6_packet_parity_value import (aggregate, body_reader, differences, matched_reader,
                                    source, split, value_reader)


def sample():
    # Two prompt tokens, then one teacher-forced decode input.
    logits = np.zeros((2, 32000), "<f4")
    logits[0, 12], logits[1, 7] = 5, 6
    choices = np.tile(np.arange(4, dtype="<i4"), (2, 12))
    decisions = np.concatenate([logits.view("<i4"), choices], axis=1)
    x = np.ones((3, 768), "<f4")
    v = np.ones((3, 256), "<f4")
    kv = np.ones((12, 4, 2, 3, 64), "<f2")
    return bytearray(b"".join(a.tobytes() for a in (decisions, x, v, kv)))


class Value(unittest.TestCase):
    def test_only_value_changes(self):
        def attention_and_mix(reader):
            a = reader.index("static int attention_rows(")
            return reader[a:reader.index("int tb_prompt_step(", a)]

        for full in (False, True):
            regular = build(free=True, full=full)
            base, trial = body_reader(regular), value_reader(regular)
            self.assertIn(source("q8_head_dot.h", READER), trial)
            self.assertEqual(trial.count("q8_head_prepare(jobs[t].in"), 1)
            self.assertEqual(trial.count("y = q8_head_dot(row"), 1)
            self.assertIn("jobs[t].out != tile[t].attn.v", trial)
            self.assertIn("value_visits!=position*LAYERS", trial)
            self.assertIn("if (type != Q8_0) abort()", trial)
            self.assertIn("y = dot(row, jobs[t].in, cols);", base)
            self.assertNotIn("y = dot(row, jobs[t].in, cols);", trial)
            self.assertEqual(attention_and_mix(trial), attention_and_mix(base))
            for text in ("y = observed_q6(", "q.d[s]*(pos - neg)", "tb_v8_affine(row, jobs[t].packed, cols)",
                         "values[layer][h][pos][i] = to_half(v[h * DIM + i])", "if (TB_IS_STOP(token)) break;"):
                self.assertIn(text, trial)
                self.assertEqual(trial.count(text), base.count(text))
            subprocess.run(["cc", "-std=c11", "-x", "c", "-fsyntax-only", "-"],
                           input=trial, text=True, check=True)

    def test_matched_driver(self):
        for transform in (value_reader, body_reader):
            reader = matched_reader(transform)
            self.assertIn("tb_step(next)", reader)
            self.assertNotIn("tb_step(token)", reader)
            self.assertIn("down_variant!=1", reader)
            self.assertIn("memcpy(v0[position+i]", reader)

    def test_logits_and_sets(self):
        a = split(sample(), 2, 2)
        b = split(sample(), 2, 2)
        b[0][1, 5] = 8
        b[1][0, 5] = [0, 1, 3, 2]
        b[1][1, 3] = [0, 1, 2, 9]
        b[4][0, 2, 1, 1, 50] = 0
        b[3][5] = -1
        counts = differences(a, b, [12, 7], [12, 5])
        self.assertEqual((counts["n"], counts["top1"], counts["first"]), (2, 1, 0))
        self.assertEqual((counts["ordered"], counts["sets"]), (2, 1))
        self.assertEqual((counts["v0_changed"], counts["k"], counts["v"]), (1, 0, 1))
        totals = aggregate([counts, counts])
        self.assertEqual(totals["logits"]["size"], 128000)
        self.assertAlmostEqual(totals["logits"]["mae"], 8/64000)
        self.assertAlmostEqual(totals["v0"]["relative_rms"], 2/768**.5)

    def test_reject_corrupt_record_or_mismatch(self):
        with self.assertRaises(ValueError):
            split(sample()[:-4], 2, 2)
        base = split(sample(), 2, 2)
        with self.assertRaises(ValueError):
            differences(base, base, [11, 7], [12])
        with self.assertRaises(ValueError):
            differences(base, base, [12, 7], [12, 6])
        for item in (2, 4):
            trial = split(sample(), 2, 2)
            trial[item].flat[0] = 0
            with self.assertRaises(ValueError):
                differences(base, trial, [12, 7], [12])


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.48
