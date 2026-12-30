"""A small asynchronous DMA plan with a known optimum and movable landing."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from .event_ir import Event, Graph
from .inventory import Quantity
from .token_cpsat import Layout, Switch, retained_prefixes, solve
from .verify_schedule import Interval
from .whole_token import Joined
from .workload import ModelWorkload


class Retention(unittest.TestCase):
    def test_staged_suffix_held_through_pi(self):
        from .prefix_timeline import PacketTime, timeline
        jobs = [PacketTime(0,2,10),PacketTime(5,3,2,True),PacketTime(5,3,2)]
        # Gate finishes at 12. With one page, the second SD starts at 15.
        self.assertEqual(timeline(jobs,pages=1,landings=2)["elapsed"],25)
        two = timeline(jobs,pages=2,landings=2)
        self.assertEqual(two,dict(elapsed=20,sd=10,pi=8,consumer=14,sd_wait_on_pi=0,
                                  pi_wait_on_use=6,posts=2))
        self.assertEqual(timeline(jobs,pages=2,landings=1)["elapsed"],22)
        with self.assertRaises(ValueError):
            timeline(jobs,pages=0,landings=2)

    def test_ordered_suffix_reuses_credit_after_pi_join(self):
        from .prefix_timeline import PacketTime, action_timeline

        packets = [PacketTime(0, 2, 10), PacketTime(10, 3, 2), PacketTime(10, 3, 2)]
        def stream(depth):
            use = ("SD_READY", "PI_ISSUE", "PI_JOIN_RESTORE", "USE", "RELEASE")
            first = [(1, op, 0, 0) for op in use]
            second = [(2, op, depth-1, 1) for op in use]
            post = (2, "SD_ISSUE", depth-1, 1)
            start = [(1, "SD_ISSUE", 0, 0)]
            return start + ([post] + first if depth == 2 else first[:3] + [post] + first[3:]) + second

        narrow, wide = (action_timeline(packets, stream(depth), pages=depth, landings=2,
                                       retained=1, boundary=1, publish_ticks=1)
                       for depth in (1, 2))
        self.assertEqual((narrow["posts"], wide["posts"]), (2, 2))
        self.assertEqual((narrow["sd_service"], wide["sd_service"]), (20, 20))
        self.assertEqual((narrow["last_post"], wide["last_post"]), (17, 2))
        self.assertEqual((narrow["last_sd_ready"], wide["last_sd_ready"]), (27, 21))
        self.assertEqual((narrow["sd_tail_wait"], wide["sd_tail_wait"]), (8, 2))
        self.assertEqual(narrow["elapsed"] - wide["elapsed"], 6)
        observed_prefix = action_timeline(packets, stream(2), pages=2, landings=2,
                                          retained=1, boundary=1, publish_ticks=1,
                                          retained_prefix_ticks=15)
        self.assertEqual(observed_prefix["sd_tail_wait"], 0)
        self.assertEqual(observed_prefix["elapsed"] - wide["elapsed"], 1)
        self.assertEqual((narrow["pi_wait"], narrow["resident_pi_wait"]), (8, 2))
        resident = action_timeline(packets, (), pages=1, landings=2, retained=3, boundary=1)
        self.assertEqual((resident["pi_wait"], resident["resident_pi_wait"]), (6, 6))
        fenced = [packets[0], packets[1], PacketTime(10, 3, 2, True)]
        resident = action_timeline(fenced, (), pages=1, landings=2, retained=3, boundary=1)
        self.assertEqual(resident["resident_pi_wait"], 8)
        with self.assertRaisesRegex(ValueError, "geometry"):
            action_timeline([PacketTime(10, -1, 2)], (), pages=1, landings=2)
        with self.assertRaisesRegex(ValueError, "prime"):
            action_timeline(packets, stream(1), pages=2, landings=2, retained=1, boundary=1)

    def test_future_ready_blocks_host_before_current_pi_join(self):
        from .prefix_timeline import PacketTime, action_timeline

        packets = [PacketTime(4, 3, 2), PacketTime(10, 3, 2)]
        actions = [(0, "SD_ISSUE", 0, 0), (1, "SD_ISSUE", 1, 0),
                   (0, "SD_READY", 0, 0), (0, "PI_ISSUE", 0, 0),
                   (1, "SD_READY", 1, 0), (0, "PI_JOIN_RESTORE", 0, 0),
                   (0, "USE", 0, 0), (0, "RELEASE", 0, 0),
                   (1, "PI_ISSUE", 1, 0), (1, "PI_JOIN_RESTORE", 1, 0),
                   (1, "USE", 1, 0), (1, "RELEASE", 1, 0)]
        price = action_timeline(packets, actions, pages=2, landings=1)
        self.assertEqual((price["sd_wait_wanted"], price["sd_wait_future"]), (4, 10))
        self.assertEqual((price["sd_wait_on_pi"], price["elapsed"]), (14, 21))

    def test_rolling_control_ticks_follow_device_and_host_edges(self):
        from .prefix_timeline import PacketTime, RollingHostTime, action_timeline

        actions = [(0, op, 0, 0) for op in ("SD_ISSUE", "SD_READY", "PI_ISSUE",
                                           "PI_JOIN_RESTORE", "USE", "RELEASE")]
        host = RollingHostTime(publish_return=2, ready_entry=3, ready_return=4,
                               pi_issue_return=1, pi_restore=7)
        price = action_timeline([PacketTime(10, 6, 2)], actions, pages=1,
                                landings=1, publish_ticks=5, host_time=host)
        self.assertEqual((price["last_post"], price["last_sd_ready"]), (3, 13))
        self.assertEqual((price["sd_wait_wanted"], price["pi_wait"], price["elapsed"]),
                         (5, 5, 32))

    def test_compatible_only_and_stable_ties(self):
        shapes = ["A", "A", "B"]
        old = [1, 1, 1]
        self.assertEqual(retained_prefixes(shapes, old, [[3,2], [1,0], [4,4]]), [2,0,1])
        self.assertEqual(retained_prefixes(shapes, old, [[4,2], [2,1], [4,4]]), old)
        # Rank two can never be chosen without paying for rank one.
        self.assertEqual(retained_prefixes(shapes, old, [[0,9], [6,5], [1,1]]), [0,2,1])

    def test_invalid_profiles(self):
        for values in ([], [[1]], [[1,-1]], [[1,False]]):
            with self.assertRaises(ValueError):
                retained_prefixes(["A"], [2], values)


class TokenSearch(unittest.TestCase):
    def setUp(self):
        def op(name, deps, rail):
            return Event(name, name, deps, (rail,), "test", name)
        events = (op("use", (), "sp"), op("arm", ("use",), "cpu"),
                  op("issue", ("arm",), "pi"), op("join", ("issue",), "cpu"))
        slots = ((0, 7), (7, 8), (8, 13), (13, 14))
        seq = {e.id:Interval(*s) for e,s in zip(events,slots)}
        prices = {k:Quantity(v.end-v.start, "cp0_tick", "synthetic", "token test")
                  for k,v in seq.items()}
        model = ModelWorkload(Graph(events,complete=True),prices,"test",{})
        self.buf = SimpleNamespace(space="rdram",id="p",address=104,
                                   range=(104,112),incoming=False,retained=False)
        self.token = Joined(model,seq,(self.buf,),{},(),(),{},{})
        self.switch = Switch(("share",), (("use","arm"),),
                             (("arm","use"),("use","join")),False,(("arm","issue"),))
        self.a = Layout((("rdram",100,116),),11)
        self.b = Layout((("rdram",120,136),),-7)

    def test_launch_and_physical_homes(self):
        for fixed in (True,False):
            s = solve(self.token,[self.switch],layouts=(self.a,self.b),fixed_order=fixed)
            self.assertEqual((s.baseline,s.ticks,s.lower_bound,s.gap),(14,9,9,0))
            self.assertTrue(s.choices[self.switch.key])
            self.assertEqual(s.witness["arm"].end,s.witness["issue"].start)
            self.assertEqual(s.addresses,{"p":124})
            self.assertEqual(s.layout,self.b)

    def test_measured_residual_changes_choice_but_never_event_prices(self):
        for delay, expected, ticks, score in ((4, True, 9, 13), (6, False, 14, 14)):
            s = solve(self.token,[self.switch],residuals={self.switch.key:(0,delay)})
            self.assertEqual(s.choices[self.switch.key],expected)
            self.assertEqual((s.ticks,s.score_bound,s.gap),(ticks,score,0))
            self.assertEqual(s.witness["issue"].end-s.witness["issue"].start,5)
        for bad in ({("x",):(0,2)}, {self.switch.key:(-1,0)}):
            with self.assertRaisesRegex(ValueError,"residual"):
                solve(self.token,[self.switch],residuals=bad)

    def test_deadline_keeps_real_incumbent(self):
        s = solve(self.token,[self.switch],layouts=(self.a,self.b),seconds=0)
        self.assertEqual((s.status,s.ticks,s.addresses),("UNKNOWN",14,{"p":104}))
        self.assertFalse(s.choices[self.switch.key])
        self.assertGreater(s.gap,0)

    def test_bad_layout_and_switch(self):
        with self.assertRaisesRegex(ValueError,"incompatible"):
            solve(self.token,layouts=(self.a,Layout((("rdram",120,135),))))
        with self.assertRaisesRegex(ValueError,"partial"):
            solve(self.token,layouts=(Layout((("rdram",108,124),)),))
        fixed = SimpleNamespace(space="rdram",id="blocked",range=(130,170))
        with self.assertRaisesRegex(ValueError,"incompatible"):
            solve(replace(self.token,reservations=(self.buf,fixed)),layouts=(self.a,self.b))
        with self.assertRaisesRegex(ValueError,"missing original"):
            solve(self.token,[replace(self.switch,initial=True)])

    def test_fallback_cannot_delay_issue(self):
        seq = dict(self.token.witness,issue=Interval(9,14),join=Interval(14,15))
        with self.assertRaisesRegex(ValueError,"launch"):
            solve(replace(self.token,witness=seq),[self.switch],seconds=0)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
