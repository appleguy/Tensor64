"""Regress the actual schedule search against an independent tiny oracle."""
from dataclasses import replace
from unittest.mock import patch
import unittest

from . import v8_native_search as s
from .buffer_planning import Budget, frontier, holes, slots, validate_leases
from .buffer_search import Lease
from .test_buffer_oracle import fixtures, oracle
from .v8_native_buffers import Call


def model(name, orders=1):
    jobs, fee = fixtures()[name]
    calls, clocks = [], {}
    for i, job in enumerate(jobs):
        cost = (job.submit, job.sd_service+job.sd_tail, job.pi_setup+job.wire+job.restore, job.wire)
        calls.append(Call(i, i*(i+1)//2, i+1, len(job.rows), 2*sum(job.rows),
                          "within" if i else None, (cost,)*orders))
        charge = dict(publish_cache=0, fast_arm=0, pi_issue=job.pi_setup, pi_wait=job.wire,
                      fast_restore=job.restore, tag_release=0)
        clocks[i+1] = [{"charges":{"fast":charge}}]*orders
    return (s.Reader({"sample": calls}, clocks, {}, {}, (0,)*orders, 0, 0, {}),
            s.Variant("within", policy=s.Policy(check=fee, reserve=jobs[0].sd_tail)))


def budget(n=2, m=2):
    return Budget(tuple(i*s.PAGE_B for i in range(n)), tuple(i*4096 for i in range(m)),
                  s.PAGE_B, 4096, "synthetic")


class Search(unittest.TestCase):
    def test_automatic_paired_allocation_matches_independent_optimum(self):
        for name, (jobs, check) in fixtures().items():
            with self.subTest(name=name):
                source, case = model(name)
                program = s.compile_program(source, budget(), case)
                score = s.search(program, exhaustive=True)
                witness = score["witness"][0]
                clocks = witness["phases"]["sample"]
                self.assertEqual(sum(clocks["foreground_ticks"].values()),score["best"]["partial"])
                self.assertIn("denied_sd_live_page",clocks["denied_attempts"])
                self.assertEqual(clocks["parallel_ticks"]["wire"],score["best"]["wire"])
                for cart, ram in budget().dimensions(len(jobs)):
                    answer = score["allocations"][f"{cart}x{ram}"]
                    floor, _ = oracle(jobs, cart, ram, check)
                    self.assertGreaterEqual(answer["partial"], floor)
                if name in ("positive", "balanced", "fees25_edge", "expensive"):
                    self.assertEqual(score["best"]["partial"], oracle(jobs, 2, 2, check)[0])
                if name in ("positive", "balanced"):
                    best = score["best"]
                    self.assertEqual((best["cart"], best["ram"]), (2,2))
                    self.assertTrue(best["plan"]["entry"])
                    self.assertGreater(score["allocations"]["1x2"]["partial"], best["partial"])
                    self.assertGreater(score["allocations"]["2x1"]["partial"], best["partial"])
                if name == "expensive":
                    self.assertEqual(score["best"]["checks"], 0)

    def test_growing_pool_not_just_hardcoded_choices(self):
        source, case = model("balanced")
        program = s.compile_program(source, budget(4,3), case)
        menu = list(s.schedules(program))
        self.assertEqual({p.ram for p in menu}, {1,2,3})
        result = s.search(program)
        self.assertEqual(result["ram_budget"], 3)
        self.assertEqual(result["evaluated"]+result["capacity_equivalents"], len(menu)*3)
        self.assertIn("2x3", result["allocations"])
        limited = s.search(s.compile_program(source, budget(1,1), case))
        self.assertEqual(set(limited["allocations"]), {"1x1"})
        self.assertEqual(limited["best"]["partial"], 56)

    def test_detect_missing_probes_and_unpriced_capacity(self):
        source, case = model("balanced")
        program = s.compile_program(source, budget(), case)
        menu = tuple(s.schedules(program))
        collapsed = tuple(p for p in menu if not p.entry)
        with self.assertRaisesRegex(ValueError, "missing schedule comparisons"):
            s.rank(program, [s.sweep(program,p) for p in collapsed], collapsed)
        shortened = [s.sweep(program,p)[:1] for p in menu]
        with self.assertRaisesRegex(ValueError, "incomplete resource"):
            s.rank(program, shortened, menu)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            s.replay(program, s.Plan(3,2,1,True))

    def test_normal_entry_with_no_preselected_depth(self):
        source, _ = model("balanced")
        doc = s.normal(source)
        self.assertIn("sizing only", doc["basis"])
        for run in doc["profiles"].values():
            self.assertTrue(set(run["allocations"]) >= {"1x1", "1x2", "2x1", "2x2"})
        with patch.object(s, "reader", return_value=source):
            self.assertEqual(s.discover(None,None,None,None,None), doc)

    def test_new_dependency_must_be_explicit(self):
        source, _ = model("balanced")
        calls = source.parts["sample"]
        calls[1] = replace(calls[1], boundary="unknown")
        with self.assertRaisesRegex(ValueError, "dependency"):
            s.normal(source)

    def test_readiness_cannot_come_from_prediction(self):
        source, case = model("balanced", 2)
        calls = source.parts["sample"]
        for i, c in enumerate(calls):
            calls[i] = replace(c, rows=12, slots=120, costs=((0,40,8,8),(0,1,8,8)))
        trace = []
        machine = s.PlannedChain(calls, source.clocks, {}, 0, case.policy, s.Plan(2,2,-1,True), trace=trace)
        machine.run()
        self.assertTrue(any(e[1]=="sd_busy" for e in trace))
        for call in calls:
            moments = {e[1]:e[0] for e in trace if e[2]==call.index}
            self.assertGreaterEqual(moments["sd_confirm"]-moments["sd_issue"], 40)
            self.assertGreaterEqual(moments["pi_issue"], moments["sd_confirm"])
            self.assertGreaterEqual(moments["consume_begin"], moments["pi_join_restore"])


class Placement(unittest.TestCase):
    def test_holes_and_guards(self):
        self.assertEqual(list(holes([(0,10)], [(2,3),(4,8)])), [(0,2),(3,4),(8,10)])
        self.assertEqual(list(slots([(0,32)],[(0,1),(16,17)],8,8)),[8,24])
        page = s.PAGE_B
        cart = dict(conditional_grant=(0,4*page), page_B=page, scratch=[0],
                    reservations=[], manifest=[dict(offset=page, file_sector=2, sectors=1)])
        ram = {"linked":{"landings":[(64,64+2*(s.BAND+s.SECTOR))]}}
        b = s.memory(cart, ram)
        self.assertEqual(b.cart,(0,2*page,3*page))
        self.assertEqual(len(b.ram),2)
        self.assertEqual(s.memory(cart,ram,extra=[(page+512, page+1024)]), b)
        with self.assertRaisesRegex(ValueError,"overlap"):
            s.memory(cart,ram,extra=[(page,page+512)])
        with self.assertRaisesRegex(ValueError,"scratch"):
            s.memory(cart,ram,extra=[(0,1)])
        with self.assertRaisesRegex(ValueError,"overlap"):
            s.memory(cart,{"linked":{"landings":[(0,256),(1,1024)]}})

    def test_short_page_fit_does_not_override_last_reader(self):
        live = [(0,Lease("ram", 2,12)), (0,Lease("ram", 12,15))]
        self.assertEqual(validate_leases(live, budget()),{"ram":1})
        with self.assertRaisesRegex(ValueError, "live reader"):
            validate_leases(live+[(0,Lease("ram", 10,11))],budget())

    def test_tied_time_keeps_real_savings(self):
        self.assertEqual(frontier([dict(t=7,b=9),dict(t=7,b=8),dict(t=8,b=4)], ("t","b")),
                         [dict(t=7,b=8),dict(t=8,b=4)])
