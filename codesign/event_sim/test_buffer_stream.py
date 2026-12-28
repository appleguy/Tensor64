"""Dependency-free regression through the ordinary Tick command."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import unittest

from .buffer_planning import widths
from .buffer_stream import compile_stream
from .v8_native_search import PAGE_B, Plan, Variant, compile_program, normal, replay, certify, search, sizing


def example():
    return dict(schema="tick-stream-v1", cart=[[0,2*PAGE_B]], ram=[[0,1024]], check=0,
                copy=1, sd_tail=0, sd_blocked=False, jobs=[
                    dict(sector=i,sectors=1,edge="within" if i else None,cpu=8,
                         checkpoints=[4],prices=[[0,8,0,8,0]]) for i in range(3)])


class Stream(unittest.TestCase):
    def test_unplaced_reader_discovers_beyond_pair(self):
        d = example()
        d["jobs"] = [dict(d["jobs"][1],sector=i,edge="within" if i else None,
                          checkpoints=list(range(1000,20000,1000)),cpu=20000)
                     for i in range(6)]
        p = compile_stream(d)["chain"]
        guess = sizing(p.reader)
        self.assertEqual((len(guess.cart),len(guess.ram)),(5,6))
        self.assertEqual((len(p.budget.cart),len(p.budget.ram)),(2,2))
        sizing_only = normal(p.reader)["profiles"]["chain"]["pressure"]
        self.assertEqual(sizing_only["ram_counts"],[1,2,3,4,6])
        self.assertEqual(sizing_only["cart_counts"],[1,2,3,4,5])
        self.assertNotIn("pressure",normal(p.reader,p.budget)["profiles"]["chain"])

    def test_real_default(self):
        result = subprocess.run([sys.executable, "-B", "-m", "codesign.event_sim", "stream"],
                                cwd=Path(__file__).resolve().parents[2],
                                input=json.dumps(example()),capture_output=True,text=True,check=True)
        for score in json.loads(result.stdout)["profiles"].values():
            times = {k:v["partial"] for k,v in score["allocations"].items()}
            self.assertEqual(times, {"1x1":56,"1x2":56,"2x1":56,"2x2":40})
            self.assertEqual(score["placement"]["geometry"],"2x2")

    def test_nonuniform_checks_and_held_out_prices(self):
        d = example()
        for row in d["jobs"]:
            row.update(checkpoints=[1,3,7],prices=[[1,9,1,8,1],[1,14,1,10,1]])
        d.update(check=1,sd_tail=1)
        p = compile_stream(d)["chain"]
        score = search(p)
        self.assertEqual(p.reader.steps[0],(1,3,7,8))
        self.assertEqual(len(score["cross_order"]),2)
        for x in score["cross_order"]:
            self.assertEqual(replay(p,Plan(**x["plan"]))[x["test"]]["partial"],x["test_ticks"])
            self.assertGreaterEqual(x["regret_ticks"],0)

    def test_width_is_not_depth(self):
        d = example()
        d.update(cart=[[0,6*PAGE_B]],cart_occupied=[[2*PAGE_B,3*PAGE_B]])
        p = compile_stream(d)["chain"]
        banks = dict(widths(p.budget))
        self.assertEqual({n:len(b.cart) for n,b in banks.items()},{1:5,2:2,3:1})
        self.assertEqual(banks[3].cart,(3*PAGE_B,))
        with self.assertRaisesRegex(ValueError,"wider groups"):
            compile_program(p.reader,banks[1],Variant("chain","pages-2"))

    def test_merged_seam_cost_has_physical_witness(self):
        d = example()
        d["ram"]=[[0,2*PAGE_B]]
        for i,j in enumerate(d["jobs"]):
            j.update(sector=i*160,sectors=160)
        p = compile_stream(d)["chain"]
        b = dict(widths(p.budget))[2]
        v = replace(p.variant,merge="pages-2",terms=replace(p.variant.terms,seam=17))
        prog = compile_program(p.reader,b,v)
        plan = Plan(1,2,1,True)
        price = replay(prog,plan)
        self.assertEqual(price[0]["seam_fee"],17)
        self.assertEqual(certify(prog,plan,price)[0]["totals"]["pi_pieces"],4)

    def test_reject_invalid_declared_edges_and_timing(self):
        for field,value in (("sectors",257),("edge","oracle"),("checkpoints",[7,3]),
                            ("retained",1024),("prices",[[-1,8,0,8,0]])):
            data = example()
            data["jobs"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compile_stream(data)
