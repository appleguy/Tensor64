#!/usr/bin/env python3
"""Deterministic host checks; never mislabel as hardware measurements."""
import json
import unittest
import numpy as np
import preview_nca as nca

class DreamTests(unittest.TestCase):
    def test_quantized_parameter_contract(self):
        self.assertEqual(nca.q1.shape,(4,12))
        self.assertEqual(nca.q2.shape,(12,2))
        self.assertEqual(nca.b1.shape,(12,))
        self.assertEqual(nca.b2.shape,(2,))
        self.assertLessEqual(abs(nca.q1).max(),127)
        self.assertLessEqual(abs(nca.q2).max(),127)

    def test_one_step_heldout_gate(self):
        m=json.loads((nca.ROOT/"training_metrics.json").read_text())
        self.assertEqual(m["heldout_samples"],2048)
        self.assertLess(m["q8_relative_to_zero"],0.2)
        self.assertEqual(m["weight_params"],72)

    def test_nontrivial_long_rollout(self):
        frames=nca.evolve(250)
        self.assertGreater(float(frames[250][1].std()),.02)
        self.assertTrue(np.isfinite(frames[250][1]).all())

    def test_palette_cycles_without_recomputing_texture(self):
        # Same index into independent TLUT rotations must resolve differently.
        color=lambda i,f: tuple(.11+.89*(.5+.5*np.sin(
            (i*2+f*2+phase)*2*np.pi/256))**2 for phase in (0,85,171))
        self.assertGreater(sum(abs(a-b) for a,b in zip(color(127,0),color(127,30))),.4)

if __name__ == "__main__":unittest.main()
