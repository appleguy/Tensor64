"""Paired rank costs keep the visible join separate from overlapped work."""
import unittest

from scripts.test_v6_logical_order_log import receipt, runner
from . import v6_order_price as p


def capture(target):
    return dict(target=target, state=target, status="complete", evidence="physical-capture",
                readback_verified=True, sram_before="saved", sram_after="saved",
                rom_zhash=runner.IMAGES[target][1], result=runner.logs.verify(target,receipt(target)))


class Fees(unittest.TestCase):
    def test_wrap_and_owner(self):
        out = p.score(capture(p.Q4))
        self.assertEqual(out["rows"][0]["excluding_pi"], 1800 - 8*14)
        self.assertEqual(out["rows"][0]["terminal"], 120)
        self.assertEqual(out["pairs"]["lookup"]["pairs"][0]["included"], False)
        self.assertEqual(out["pairs"]["order"]["pairs"][0]["included"], True)
        self.assertEqual(out["pairs"]["lookup"]["median"]["total"], 0)
        self.assertEqual(out["metrics"]["pi_bytes"], 189440)
        self.assertEqual(p.unpack(180), (0,1,3,2))
        self.assertEqual(p.unpack(99), (3,0,2,1))
        with self.assertRaises(ValueError):
            p.unpack(0)

    def test_q6_modes(self):
        out = p.score(capture(p.Q6))
        self.assertEqual(out["pairs"]["ac"]["pairs"][0]["ids"], [17,16])
        self.assertEqual(out["pairs"]["ac"]["pairs"][1]["ids"], [18,19])
        self.assertEqual(out["rows"][0]["excluding_pi"], 1029)
        self.assertEqual(out["metrics"]["requests"], 48)
        self.assertTrue(out["transfer_assumption"]["identity_proxy"])

    def test_no_speedup_for_noise_or_double_charge(self):
        group = dict(median=dict(total=9, excluding_pi=-30, lookup=11),
                     ranges=dict(total=[-9,100], excluding_pi=[-120,52], lookup=[2,19]))
        self.assertEqual(p.quote(group,"lookup"), dict(nominal=11,high=52,outer=9,selector=11))

    def test_bad_rank_and_unmatched_capture(self):
        r = capture(p.Q4)
        r["result"]["cases"][3]["ranks"][2]["logical"] = 2
        with self.assertRaises(ValueError):
            p.score(r)
        r = capture(p.Q6)
        r["result"]["cases"][19]["check"]["plane_bad"] = 1
        with self.assertRaises(ValueError):
            p.score(r)
        r = capture(p.Q4)
        r["result"]["timing_usable"] = False
        with self.assertRaises(ValueError):
            p.score(r)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.159
