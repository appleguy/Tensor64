import unittest

from .issue_choice import choose_kernel_schedule
from .whole_split import exposed_cold_sd


class JointKernelChoice(unittest.TestCase):
    def test_shorter_projection_loses_when_it_exposes_sd_and_adds_host_work(self):
        # The candidate wins with serial SD. With an early post, its shorter
        # use loses the hidden SD ticks that had justified its extra host cost.
        def candidates(early):
            return {("stock", "same"): dict(kernel_ticks=10, rsp_cycles=12,
                                           sd_ticks=exposed_cold_sd(9, 10, early=early),
                                           pi_ticks=2, other_ticks=0),
                    ("short", "same"): dict(kernel_ticks=4, rsp_cycles=5,
                                           sd_ticks=exposed_cold_sd(9, 4, early=early),
                                           pi_ticks=2, other_ticks=2)}

        incumbent = ("stock", "same")
        self.assertEqual(choose_kernel_schedule(candidates(False), incumbent)[0], ("short", "same"))
        self.assertEqual(choose_kernel_schedule(candidates(True), incumbent)[0], incumbent)
        unknown = candidates(False)
        unknown[incumbent]["sd_ticks"] = None
        self.assertEqual(choose_kernel_schedule(unknown, incumbent)[0], incumbent)
