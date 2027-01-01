import unittest
from unittest.mock import patch

from geometry import Lease, PlacementError, reservations, reserve
from linked_layout import checked_geometry
import joint
import plan
from replay_idle import BINS_MS, describe
from test_joint_reply import MACHINE, WORK, layout


def reservation(name="visual", **fields):
    return dict(dict(name=name, space="ram", bytes=512, windows=[[None, None]]), **fields)


class ReservationTest(unittest.TestCase):
    def test_repack_moves_kept_block_and_checks_layout(self):
        start = plan.RDRAM[0]
        choice = (1, 1, 0, "first", 0)
        with patch.object(plan, "RAM", (start, start+5184)):
            plan.configure(WORK, MACHINE)
            baseline = plan.run(choice, True)
            plan.configure(dict(WORK, fixed=[reservation()]), MACHINE)
            proposed = plan.run(choice, True)
            self.assertEqual((baseline[1][2], proposed[1][2]), (1, 0))
            self.assertEqual(len(proposed[3]), 3)
            self.assertTrue(any(x.name == "visual" for x in proposed[5]["geometry"].leases))
            delta = plan.reservation_delta(baseline, proposed)["delta"]
            self.assertGreater(delta["reply_ms"], 0)
            self.assertGreater(delta["first_ms"], 0)
            self.assertGreater(delta["later_token_ms"], 0)
            with self.assertRaisesRegex(PlacementError, "visual.*do not fit"):
                plan.configure(dict(WORK, fixed=[reservation(bytes=10_000_000)]), MACHINE)

    def test_cartridge_reservation_replans_a_movable_home_to_card(self):
        base = 0x10000000
        work = dict(WORK, pool=[dict(name="weight", bytes=512, uses=1)], score_once=True,
                    cart_windows=[(base, base + 6144)])
        start = plan.RDRAM[0]
        choice = (1, 1, 1, "first", 0)
        with patch.object(plan, "RAM", (start, start+4656)):
            plan.configure(work, MACHINE)
            self.assertEqual(plan.run(choice)[1][3], 0)
            plan.configure(dict(work, fixed=[reservation(space="cart", bytes=1024)]), MACHINE)
            result = plan.run(choice, True)
            self.assertEqual(result[1][3], 1)
            self.assertEqual(len(result[4]), 1)

    def test_explicit_disjoint_windows_and_linked_bounds(self):
        address = 0x10000000
        rows = [reservation("first", space="cart", address=address, windows=[[0, 1]]),
                reservation("later", space="cart", address=address, windows=[[1, None]])]
        windows = dict(cart=[(address, address + 1024)])
        leases = reserve(windows, reservations(rows))
        self.assertEqual([lease.address for lease in leases], [address, address])
        with self.assertRaisesRegex(PlacementError, "first"):
            reserve(windows, reservations(rows), [Lease("cart", address, 512, "fixed")])
        doc = layout("ram")
        doc["fixed"] = [reservation(address=doc["landing"]["blocks"][0])]
        with self.assertRaisesRegex(PlacementError, "visual"):
            checked_geometry(doc)

    def test_cpu_slack_and_rsp_tail_are_charged(self):
        choice = (1, 1, 0, "first", 0)
        row = reservation(cpu_ms=.2, rsp_ms=.3, max_delay_ms=1.)
        plan.configure(dict(WORK, fixed=[row], score_once=True), MACHINE)
        result = plan.run(choice, True)
        details = result[5]
        self.assertAlmostEqual(details["elapsed_ms"], 1.3)
        self.assertEqual([(x["unit"], x["start_us"], x["end_us"]) for x in details["reserved_work"]],
                         [("CPU", 0., 200.), ("RSP", 1000., 1300.)])
        self.assertAlmostEqual(details["token_pieces"][0]["cpu"]["busy"]["total_ms"], .2)
        plan.configure(dict(WORK, fixed=[dict(row, max_delay_ms=.5)], score_once=True), MACHINE)
        tight = plan.run(choice, True)
        self.assertEqual(tight[5]["reserved_work"][0]["start_us"], 0.)
        self.assertAlmostEqual(tight[5]["elapsed_ms"], 1.3)
        clash = [reservation(name, cpu_ms=.2, max_delay_ms=0.) for name in ("one", "two")]
        plan.configure(dict(WORK, fixed=clash, score_once=True), MACHINE)
        self.assertIn("overlapping CPU start deadlines", plan.run(choice)[1])

    def test_windows_limit_compute_to_one_token(self):
        choice = (1, 1, 0, "first", 0)
        stage = WORK["stages"][0]
        work = dict(WORK, score_once=True, stages=[stage, dict(stage, op="later", token_start=True)],
                    fixed=[reservation(cpu_ms=.1, windows=[["first decode", "second decode"]])])
        plan.configure(work, MACHINE)
        result = plan.run(choice, True)
        self.assertEqual(result[5]["reserved_cpu_ms"], [0., .1])
        self.assertEqual(result[5]["token_marks_ms"], [1., 2.])

    def test_ordered_transfer_polling_is_cpu_idle(self):
        program = [dict(id="work", resource="CPU", work_us=20),
                   dict(id="poll", resource="PI", pi_class="default", starts=1, bytes=512,
                        after=["work"]),
                   dict(id="next", resource="CPU", work_us=20, after=["poll"])]
        stage = dict(op="fixed", pre_cpu=0, pre_rsp=0, blocks=[], program=program)
        plan.configure(dict(WORK, stages=[stage], score_once=True), MACHINE)
        result = plan.run((1, 1, 0, "first", 0), True)
        cpu = result[5]["token_pieces"][0]["cpu"]
        self.assertEqual(cpu["busy"]["count"], 2)
        self.assertAlmostEqual(cpu["busy"]["total_ms"], .04)
        self.assertEqual(cpu["idle"]["count"], 1)

    def test_union_cut_and_histogram(self):
        result = describe({"CPU": [(0, 120), (100, 180), (500, 700)], "RSP": []}, 50, 750)
        self.assertEqual(result["cpu"]["busy"]["count"], 2)
        self.assertAlmostEqual(result["cpu"]["busy"]["total_ms"], .33)
        self.assertAlmostEqual(result["cpu"]["idle"]["longest_ms"], .32)
        self.assertEqual(result["cpu"]["idle"]["histogram"], [0, 1, 1, 0, 0, 0])
        self.assertEqual(len(result["rsp"]["idle"]["histogram"]), len(BINS_MS)+1)
        self.assertEqual(result["rsp"]["busy"]["count"], 0)

    def test_joint_reports_matched_reservation_cost_per_prefix(self):
        variants = [dict(name="packed", choice=(1, 1, 0, "first", 0))]
        program = [dict(id="body", resource="RSP", work_us=500)]
        case = dict(name="prompt", prompt_tokens=1, routes=[{}], mandatory_prompt=[],
                    prompts=dict(packed=program))
        row = reservation(cpu_ms=.6)
        out = joint.solve_replies(plan, dict(WORK, fixed=[row]), MACHINE, [case], variants, [1, 2])
        short, long = out["reservation_cost"]["rows"]
        self.assertAlmostEqual(short["delta"]["first_ms"], .6)
        self.assertAlmostEqual(short["delta"]["cpu_ms"], .6)
        self.assertAlmostEqual(long["delta"]["first_ms"], 0.)
        self.assertAlmostEqual(long["delta"]["cpu_ms"], .6)
        self.assertAlmostEqual(long["delta"]["reply_ms"], 0.)

    def test_joint_fragmentation_is_third(self):
        variants = [dict(name=name, layout=layout("ram"), choice=(1, 1, 0, "first", 0))
                    for name in ("longer", "more_cpu", "split", "single")]
        work = lambda name, duration, ready=0: dict(id=name, resource="CPU", work_us=duration, ready_us=ready)
        rsp = dict(id="rsp", resource="RSP", work_us=500)
        case = dict(name="same", prompt_tokens=1, routes=[], mandatory_prompt=[],
                    prompts=dict(longer=[work("a", 500.001), dict(rsp, work_us=500.001)],
                                 more_cpu=[work("a", 500), rsp],
                                 split=[work("a", 50), work("b", 50, 300), rsp],
                                 single=[work("a", 100), rsp]))
        out = joint.solve_replies(plan, WORK, MACHINE, [case], variants, [1])
        self.assertEqual(out["layout"]["name"], "single")


if __name__ == "__main__":
    unittest.main()
