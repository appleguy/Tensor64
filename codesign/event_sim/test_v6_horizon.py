"""Small synthetic checks for cross-token lifetimes and the sample boundary."""
from dataclasses import replace
import unittest

from .test_v6_search_adapter import model
from . import v6_horizon as h


class HorizonTest(unittest.TestCase):
    def setUp(self):
        self.model = model()
        self.p = h.Programs(self.model.prompts[1:])
        self.seq = self.model.prompts[0]
        self.data = dict(sweeps=[dict(sweep=50000,pi=48000)],
                         media={"j":{"resident1":{"8":list(range(1000,9000,1000))}}})

    def test_future_invariant_even_when_lookahead_oracle_changes(self):
        other = self.model.prompts[2]
        self.p = h.Programs([self.model.prompts[1],[replace(s,input_id=s.input_id+10) for s in other]])
        rows = list(self.p.rows(self.seq))
        changed = [replace(self.seq[0],next_id=900),
                   replace(self.seq[1],input_id=900,layers=self.model.prompts[2][0].layers)]
        altered = list(self.p.rows(changed))
        self.assertEqual(rows[0][0],altered[0][0])
        self.assertNotEqual(rows[0][1],altered[0][1])
        self.assertTrue(set(h.ORACLES).isdisjoint(rows[0][0]))
        self.assertEqual(rows,list(self.p.rows(self.seq)))

    def test_static_exact_and_every_program_distinct(self):
        pins,plan = h.d.control(self.model,0,h.POOL,8)
        fold = self.model.fold(0,pins)
        rows = list(self.p.rows(self.seq))
        control = [h.token_plan(self.p.order,row,"static",0,detail=True) for row in rows]
        replay = h.Replay(self.model,fold,plan,"resident1",self.data)
        self.assertEqual(replay.score("static",0,control)["gain"],[0,0])
        for a,b in zip(control,fold["steps"]):
            self.assertEqual([r["post"] for r in a["rows"]],
                             [r["slates"]["table128"] for r in b["layers"]])
        for method,n in h.choices():
            p = h.token_plan(self.p.order,rows[0],method,n,detail=True)
            self.assertEqual(len(set(p["chosen"])),n)
            self.assertEqual(sum(c//3**r%3 for c in p["codes"] for r in range(4)),len(p["used"]))
            for layer in p["rows"]:
                self.assertEqual(len(set(layer["post"])),8)
                self.assertFalse(any((layer["layer"],v) in p["chosen"] for v in layer["post"]))

    def test_ring_post_after_join_and_terminal_charge(self):
        price = self.model._demand("resident1","band")
        _,sent,wraps,depth,events = h.issue(price,[80],62,63,350,detail=True)
        self.assertEqual(events[0]["cuts"],[(62,2),(0,61)])
        self.assertEqual((events[0]["observed"],depth),(125,63))
        self.assertEqual(events[1]["post_input_head"],133)
        self.assertEqual(events[1]["demand"][0]["actual_head"],133)
        self.assertEqual(sent,165)
        self.assertGreaterEqual(wraps,2)
        pins,plan = h.d.control(self.model,0,h.POOL,8)
        replay = h.Replay(self.model,self.model.fold(0,pins),plan,"resident1",self.data)
        plans = [h.token_plan(self.p.order,r,"last_pair",63) for r in self.p.rows(self.seq)]
        row = replay.score("last_pair",63,plans,loads=[63,0,3])
        self.assertGreater(row["terminal"],0)
        self.assertEqual(sum(row["gain"]),sum(row["raw"])-sum(row["host"])-row["terminal"])

    def test_lease_and_late_drain(self):
        table = {("static",0):10,("last_top",63):1}
        self.assertEqual(h.select_menu(table,8070632),("last_top",63))
        self.assertEqual(h.select_menu(table,8*h.MIB-h.DISPLAY),("static",0))
        srv = self.model.services["resident1"]
        self.assertEqual(h.head(srv,self.data,0)["extra"],0)
        self.assertGreater(h.head(srv,self.data,63)["drain"],0)
        with self.assertRaises(ValueError):
            h.head(srv,self.data,64)

    def test_static_pair_charges_no_cross_reads(self):
        p = h.Programs([self.seq])
        order = h.fixed_pair_order(p)
        self.assertEqual(order[:6],p.order[:6])
        self.assertEqual(len(set(order)),69)
        plan = h.token_plan(order,next(p.rows(self.seq)),"static_pair",0)
        self.assertEqual(plan["cross"],0)
        self.assertEqual(plan["static"],69)
        self.assertEqual(plan["post"],96-69)

    def test_carry_forward_only_credits_real_lifetime(self):
        live,missing = h.patch_slots({"a":0,"b":1},["b","c"],2)
        self.assertEqual((live,missing),({"b":1,"c":0},["c"]))
        plans = [dict(chosen=["a","b"],used={"a"}),
                 dict(chosen=["b","c"],used={"b"}),
                 dict(chosen=["c","b"],used={"b"})]
        self.assertEqual(h.retained(plans,["d","a"],2),([2,1,0,2],1,2))
        with self.assertRaises(ValueError):
            h.patch_slots(live,["c","c"],2)


if __name__=="__main__":
    unittest.main()
