"""Visual control and fusion smoke tests, all CPU and deterministic."""
import unittest
import numpy as np
import life
from baselines import Cyclic, Particles
from fusion import Fusion


class VisualTests(unittest.TestCase):
    def test_cyclic_moves(self):
        w=Cyclic()
        old=w.phase.copy()
        for _ in range(50):w.step()
        self.assertGreater(np.count_nonzero(w.phase!=old),40)

    def test_particles_bounded_and_varying(self):
        w=Particles()
        for _ in range(100):w.step()
        self.assertTrue(np.isfinite(w.state).all())
        self.assertGreater(float(w.state[:,:,1].std()),.02)

    def test_fusion_reproducible_and_interactive(self):
        a=Fusion("bloom",17);b=Fusion("bloom",17)
        for _ in range(60):a.step();b.step()
        self.assertTrue(np.array_equal(a.state,b.state))
        a.disturb("nutrient")
        a.step();b.step()
        self.assertGreater(float(np.max(abs(a.state-b.state))),.02)

if __name__=="__main__":
    unittest.main()
