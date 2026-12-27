from dataclasses import replace
from unittest import TestCase
from .overlap_budget import Budget


class OverlapTest(TestCase):
    b = Budget(2000,100,2_000_000,1_000_000,2,1)

    def test_limits_compete(self):
        v = self.b.price(900)
        self.assertEqual(v["ideal_ms"],2100)
        self.assertEqual(v["required_speed"],2.5)
        self.assertAlmostEqual(v["sd_removed"],0.1)
        self.assertAlmostEqual(v["pi_removed"],0.1)
        self.assertEqual(self.b.price(900, speed=2.5)["longest"],["pi","sd"])
        self.assertEqual(self.b.price(900, speed=2.5, pi_kept=.8)["longest"],["sd"])
        v = self.b.price(900, speed=2.5, pi_kept=.9, sd_kept=.9)
        self.assertEqual(v["excess_ms"],0)
        self.assertEqual(v["longest"],["compute","pi","sd"])

    def test_setup_and_zero_traffic(self):
        v = replace(self.b,pi_bytes=0,sd_bytes=0).price(100,speed=1000)
        self.assertEqual((v["pi_removed"],v["sd_removed"]),(0,0))
        self.assertIsNone(v["required_speed"])
        self.assertEqual(v["ideal_ms"],102)

    def test_invalid(self):
        for bad in ({"sd_kept":1.1},{"pi_kept":-1},{"speed":0}):
            with self.assertRaises(ValueError):
                self.b.price(1000,**bad)
        with self.assertRaises(ValueError):
            replace(self.b,sd_mb_s=0).price(900)

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.18
