import unittest

import plan
from route_workload import expand_routes


def workload(guesses=None):
    expert = lambda name, sector: [[dict(name=name, bytes=512, cpu=0, rsp=10, home="card", sd_sector=sector)]]
    d = dict(sd_clock_mhz=100, model="fixture", ram_fixed=[], cart_fixed=[], score_once=True, stages=[
        dict(op="dense", pre_rsp=0, pre_cpu=0, blocks=[
            dict(name="router", bytes=512, cpu=0, rsp=100, home="cart"),
            dict(name="attention", bytes=512, cpu=0, rsp=5000, home="cart")]),
        dict(op="experts", pre_rsp=0, pre_cpu=0, blocks=[], route_layer="L0",
             known_after="dense", guess_after="router"),
    ], routes={"L0": [0, 1]}, route_layers={"L0": [expert("e0", 100), expert("e1", 900), expert("e2", 2000)]})
    return dict(d, route_guesses=guesses) if guesses is not None else d


MACHINE = dict(pi=dict(min_start_us=10),
               sd=dict(join_lead_us=50, short_skip_us=20, short_skip_sectors=512,
                       clocks={"100": dict(rate_MBps=40, fixed_us=330, jump_us=120)}))


def run(guesses=None, **extra):
    plan.configure(dict(expand_routes(workload(guesses)), **extra), MACHINE)
    return plan.run((4, 2, 2, "first", 0), True)


def finish(result):
    return max(use["last"] for use in result[8])


class EarlyGuessTest(unittest.TestCase):
    def test_guess_moves_its_read_before_the_route_and_not_its_compute(self):
        today, early = run(), run({"L0": [0]})
        self.assertLess(early[4][0]["start"], today[4][0]["start"])
        self.assertLess(early[4][0]["start"], 5000)
        self.assertTrue(early[4][0]["guess"])
        self.assertFalse(early[4][1]["guess"])
        first = next(u for u in early[8] if u["name"] == ("b", 2))
        self.assertGreaterEqual(first["first"], first["gate_time"])
        self.assertLess(finish(early), finish(today))

    def test_wrong_guess_earns_nothing_and_right_guesses_go_first(self):
        self.assertEqual(finish(run({"L0": [2]})), finish(run()))
        blocks = expand_routes(workload({"L0": [1]}))["stages"][1]["blocks"]
        self.assertEqual([b["name"] for b in blocks], ["e1", "e0"])

    def test_guess_needs_a_producer(self):
        d = workload({"L0": [0]})
        d["stages"][1].pop("guess_after")
        with self.assertRaisesRegex(ValueError, "producer fence"):
            expand_routes(d)
        d = workload({"L0": [0]})
        d["stages"][1]["guess_after"] = "missing"
        plan.configure(expand_routes(d), MACHINE)
        self.assertIn("missing", plan.run((4, 1, 2, "first", 0), True)[1])

    def test_packed_pages_share_one_landing_page(self):
        apart, packed = run(), run(packed_card_pages=True)
        self.assertNotEqual(apart[4][0]["page"], apart[4][1]["page"])
        self.assertEqual(packed[4][0]["page"], packed[4][1]["page"])
        self.assertEqual(packed[4][1]["to"] - packed[4][0]["to"], 512)
