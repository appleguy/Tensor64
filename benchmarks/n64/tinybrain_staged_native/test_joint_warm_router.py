"""Check SDK landing selection independently of the planner's workload scoring."""
import unittest
from unittest.mock import Mock

import joint_warm_router as wr


class WarmRouter(unittest.TestCase):
    def setUp(self):
        self.nm = ("803244c0 00019a00 b buffer\n800cb500 0000d200 b projection_input\n"
                   "800b1000 000004e0 b jr_rows\n800b14e0 00000034 b jr_layers\n")
        self.link = Mock()
        self.link.read_text.return_value = self.nm
        self.choices = dict(warm_router=dict(mode="view"), router_grant=None)

    def test_scout_has_no_permit(self):
        self.assertEqual(wr.offer(self.choices, {}, None, True), self.choices)
        seed = dict(mode="view", steps=11)
        wr.bind(seed, cap=11, sizing=True).verify(self.nm)
        with self.assertRaises(ValueError):
            wr.bind(seed, cap=11, sizing=False, nm=self.nm)

    def test_separate_projection_and_native_grants(self):
        projection = [0x800cb500, 0x800d8700]
        result = wr.offer(self.choices, dict(router_grant=projection), self.link, False)
        self.assertEqual(result["router_grant"], projection)
        self.assertEqual(result["warm_router"]["grant"], [0x803244c0, 0x803366c0])
        self.assertNotIn("grant", self.choices["warm_router"])
        arm = wr.bind(dict(result["warm_router"], steps=11), cap=11, sizing=False, nm=self.nm)
        arm.verify(self.nm)
        for old, new in (("803244c0", "80324480"), ("00019a00", "00010000"),
                         ("000004e0", "000001e0"), ("00000034", "00000014")):
            with self.assertRaises(ValueError):
                arm.verify(self.nm.replace(old, new))

    def test_stale_offer_rejected_before_link(self):
        for grant in ([0x803244c0, 0x803344c0], [0x800cb500, 0x800d8700], None):
            with self.assertRaises(ValueError):
                wr.offer(dict(warm_router=dict(mode="view", grant=grant)), {}, self.link, False)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
