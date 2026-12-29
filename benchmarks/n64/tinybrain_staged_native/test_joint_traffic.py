"""Check physical demand reconciliation against synthetic joint receipts."""
import unittest

from joint_receipt import validate
from joint_traffic import expert_io, reconcile
from test_joint_receipt import sample


class TestTraffic(unittest.TestCase):
    def test_replacement_changes_only_sd(self):
        result = validate(sample((31928, 7)))
        log = """probe phase 1 fixed (1, 4200, 110284800, 4200, 110284800, 896, 23724032, 0, 0) candidate (1, 4200, 110284800, 4200, 110284800, 896, 23724032, 0, 0)
probe phase 2 fixed (2, 784, 20389888, 1344, 35291136, 0, 0, 560, 14901248) candidate (2, 756, 19703808, 1344, 35291136, 0, 0, 588, 15587328)"""
        fixed = reconcile(result, expert_io(log, "probe", "fixed"))
        changed = reconcile(result, expert_io(log, "probe", "candidate"))
        self.assertEqual(fixed[:2], changed[:2])
        self.assertEqual(fixed[2]["capture_sd"], fixed[2]["replay_sd"])
        self.assertEqual(changed[2], dict(fixed[2], replay_sd=fixed[2]["replay_sd"]-686080))
        self.assertEqual(fixed[2]["pi_valid"], 1023 + 48*16*28416 + 288*(18944+26880)
                         + 20160000 + 336*28416 + 48*52224)
        for bad in ("", log.replace("phase 2", "phase 3"),
                    log.replace("20389888", "20389889")):
            with self.assertRaises(ValueError):
                reconcile(result, expert_io(bad, "probe", "fixed"))


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
