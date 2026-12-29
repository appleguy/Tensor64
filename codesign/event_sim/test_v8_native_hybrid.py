import unittest
from types import SimpleNamespace

from .v8_native_hybrid import expert_leases, native_history
from .v8_native_residency import EXPERT_SLOT, PAGE
from .v8_sd_profile import Callback


class HybridTests(unittest.TestCase):
    def test_four_prefill_three_decode_live_history(self):
        tape = "PROMPT\tb18\t12,13\nOUT\tb18\t25,7"
        prefill = ",".join(["0,1,2,3"] * 24)
        decode = ",".join(["4,5,6"] * 12)
        routes = (f"STEP\tb18\t4\tfree\t0\t13\t25\t{prefill}\n"
                  f"STEP\tb18\t3\tfree\t1\t25\t7\t{decode}\n")
        prompt, predictions, groups = native_history(tape, routes, "b18", decode_rank=3)
        self.assertEqual(prompt, [12, 13])
        self.assertEqual(predictions, [25, 7])
        self.assertEqual(groups, [[[0, 1, 2, 3]] * 24, [[4, 5, 6]] * 12])
        with self.assertRaises(ValueError):
            native_history(tape, routes, "b18")
        with self.assertRaises(ValueError):
            native_history(tape, routes.replace("4,5,6", "4,5,5"), "b18", decode_rank=3)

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
