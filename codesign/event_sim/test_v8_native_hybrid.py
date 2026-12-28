import unittest
from types import SimpleNamespace

from .v8_native_hybrid import expert_leases
from .v8_native_residency import EXPERT_SLOT, PAGE
from .v8_sd_profile import Callback


class HybridTests(unittest.TestCase):
    def test_prefill_admits_only_from_observed_prompt_and_keeps_slot(self):
        def band(expert, phase, jobs, index):
            return SimpleNamespace(layer=0, expert=expert, jobs=jobs, phase=phase, item="gate", number=0), Callback(
                index, index, phase, "gate", "direct", 256*expert, 204, 0, 204*512)

        inputs = [band(1, "prefill", 5, 0), band(2, "prefill", 1, 1),
                  band(2, "decode1", 1, 2), band(1, "decode2", 1, 3)]
        work = {i: pair[0] for i,pair in enumerate(inputs)}
        r, trans = expert_leases([x[1] for x in inputs], work, 2*PAGE, 1, 2*PAGE+EXPERT_SLOT)
        self.assertEqual(r["selected"], [{"layer": 0, "expert": 1, "prompt_visits": 5}])
        self.assertEqual([x["fill_callback"] for x in r["leases"]], [0, 0])
        self.assertEqual([x["cart_byte"] for x in r["leases"]], [2*PAGE, 2*PAGE])
        self.assertEqual(list(trans), [0, 3])
        self.assertEqual(r["total"]["sd_saved_B"], 204*512)

    def test_rejects_misaligned_start_and_overflow(self):
        with self.assertRaises(ValueError):
            expert_leases([], {}, PAGE+512, 0)
        with self.assertRaises(ValueError):
            expert_leases([], {}, PAGE, 1, PAGE+EXPERT_SLOT-512)
