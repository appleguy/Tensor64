"""Small geometry, boundary and counterexamples for the HAC/HAF prices."""
import unittest

from . import haidass_acc_price as h


class CommandPrices(unittest.TestCase):
    def setUp(self):
        self.probe = h.Fixture("w", h.Receipt(13, 91, 89, 99, 2), h.Receipt(14, 72, 70, 75, 2))

    def cost(self, policy, arm="b", **kw):
        inputs = dict(same=True, pi_left=0, fallback=117, restore=7)
        return h.price(self.probe, arm, policy, **(inputs | kw))

    def test_descriptors(self):
        for name, count, traffic in (
                ("w", 417, 90176), ("m", 358, 77312), ("l", 338, 81728), ("s", 122, 25856)):
            shape = h.footprint(name)
            self.assertEqual((shape["requests"], shape["sp_bytes"]), (count, traffic))
            route = dict(groups=shape["k"]//64, strips=shape["outputs"]//32,
                         base=shape["dram"], operand_bytes=traffic,
                         scale=shape["dram"] + shape["bytes"]//1032*1024,
                         rows=[{k:shape[k]+i*h.PITCH for k in ("act","sums","out")} for i in range(4)])
            self.assertEqual(h.match(route), (name, True))
            route["rows"][3]["out"] += 8
            self.assertEqual(h.match(route), (name, False))
            with self.assertRaises(ValueError):
                h.match(route | {"scale": route["scale"]-8})

    def test_setup_is_separate_and_submit_already_charged(self):
        self.assertEqual(self.cost("carry").duration, 14+2+72+7)
        self.assertEqual(self.cost("gapless").duration, 14+72+7)
        self.assertEqual(self.cost("cached", pointer_only=3).duration, 3+2+72+7)
        self.assertEqual(self.cost("dispatch").duration, 14+2+72+7+1000)

    def test_release_before_issue(self):
        self.assertTrue(self.cost("issue", pi_left=16).substituted)
        self.assertFalse(self.cost("issue", pi_left=17).substituted)
        self.assertFalse(self.cost("idle", pi_left=1).substituted)
        with self.assertRaises(ValueError):
            self.cost("barrier", pi_left=1)

    def test_no_credit_retains_same_fallback(self):
        for policy, args in (("idle", dict(pi_left=1)), ("address", dict(same=False))):
            self.assertEqual(self.cost(policy, "a", **args), self.cost(policy, "b", **args))
        self.assertEqual(self.cost("neutral", pi_left=1).command, self.probe.a.total)
        self.assertEqual(self.cost("address", same=False).duration, 14+117+7)

    def test_independent_extrema(self):
        self.assertEqual(self.cost("fast").command, 70)
        self.assertEqual(self.cost("slow").command, 75)
        with self.assertRaises(ValueError):
            self.cost("slope")


if __name__ == "__main__":
    unittest.main()
