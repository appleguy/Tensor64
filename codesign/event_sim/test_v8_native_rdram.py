import unittest

from .v8_native_buffers import Call
from .v8_native_rdram import Chain, Policy


def fixture(policy, depth=2):
    calls = [Call(i, 16*i, 16, 64, 400, "within", ((5, 50, 38, 30),))
             for i in range(4)]
    fast = dict(publish_cache=2, fast_arm=1, pi_issue=2, pi_wait=30,
                fast_restore=2, tag_release=1)
    trace = []
    result = Chain(calls, {16: [{"charges": {"fast": fast}}]}, {1: 512},
                   depth, 0, policy, trace).run()
    return result, trace


class SecondLandingTest(unittest.TestCase):
    def test_pi_can_overlap_cpu_but_no_cart_control_access(self):
        result, trace = fixture(Policy(rows=8, check=3, reserve=2, retained=7))
        live = None
        for _, event, call in trace:
            if event == "pi_issue":
                self.assertIsNone(live)
                live = call
            elif event == "pi_join_restore":
                self.assertEqual(call, live)
                live = None
            elif event.startswith("sd_"):
                self.assertIsNone(live)
        self.assertIsNone(live)
        self.assertGreater(result["pi_math_overlap"], 0)
        self.assertEqual(result["rdram_peak"], 2)
        self.assertEqual(result["sector_copy_count"], 7)
        self.assertEqual(result["sd_commands"], 4)
        self.assertEqual(result["pi_commands"], 4)

    def test_page_not_reused_until_pi_restores(self):
        result, trace = fixture(Policy(rows=8, check=3, reserve=2), depth=1)
        self.assertEqual(result["cart_peak"], 1)
        events = [(event, i) for _, event, i in trace]
        self.assertLess(events.index(("pi_join_restore", 0)), events.index(("sd_issue", 1)))

    def test_slow_cpu_charge_and_wire_partition(self):
        fast, _ = fixture(Policy(rows=8, check=3, reserve=2, wire_pct=50))
        slow, _ = fixture(Policy(rows=8, check=3, reserve=2, wire_pct=50, cpu_slow_pct=20))
        self.assertEqual(fast["wire"], 60)
        self.assertGreater(slow["cpu_stretch"], 0)
        self.assertEqual(slow["work"], fast["work"])

    def test_blocked_sd_delays_first_successor_return(self):
        _, ordinary = fixture(Policy(rows=4, check=1, reserve=2))
        _, blocked = fixture(Policy(rows=4, check=1, reserve=2, sd_blocked=True))
        when = lambda events: next(t for t, tag, i in events if tag == "sd_confirm" and i == 1)
        self.assertGreater(when(blocked), when(ordinary))
