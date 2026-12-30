"""A changed matrix layout must change which handoffs can be issued."""
from dataclasses import replace
from unittest import TestCase

from codesign.tick_e2e import resident_handoff, token_cpsat, whole_token
from codesign.tick_e2e.event_ir import Graph
from codesign.tick_e2e.joint_residency import Reservation
from codesign.tick_e2e.test_token_boundaries import plan
from resident_cuts_v6 import records, validate


def wave(dst):
    p = plan()
    tx, = p.transfers
    tx.events["pi_issue"] = "pi"
    tx.cart, tx.ram = "src", "dst"
    def rename(k):
        return "packet.post" if k == "post" else k
    p.graph = Graph(tuple(replace(e, id=rename(e.id),
                                  prerequisites=tuple(map(rename, e.prerequisites)))
                          for e in p.graph.events), complete=True)
    for index in (p.witness, p.event_prices):
        index["packet.post"] = index.pop("post")
    p.reservations = (
        Reservation("src", "b", "cart", 1024, 64, (1024,1088), None,None,
                    "packet.post","packet.post","join",True,True),
        Reservation("dst", "b", "rdram", dst, 64, (dst,dst+64), None,None,
                    "pi","join","use",False,False))
    return p


class ResidentCuts(TestCase):
    def test_post_can_pass_retirement_but_join_still_waits(self):
        from codesign.tick_e2e.inventory import Quantity
        tick = Quantity(2, "cp0_tick", "synthetic", "drain")
        base = whole_token.join([("a", wave(256), None), ("b", wave(320), None)],
                                after={"a": [("finish", tick), ("release", tick)]})
        for active, ticks in (((), 30), (("b",), 26)):
            x, picks = resident_handoff.bind(base, ("b",), active=active)
            self.assertEqual(x.verify(x.witness), ticks)
            self.assertGreaterEqual(x.witness["1/join"].start, x.witness["token.0.after.1"].end)
            result = token_cpsat.solve(x, picks)
            self.assertEqual(result.ticks, 26)
            self.assertLessEqual(result.witness["1/packet.post"].end, result.witness["0/use"].start)
            self.assertGreaterEqual(result.witness["1/join"].start, result.witness["token.0.after.1"].end)

    def test_switch_and_drain(self):
        base = whole_token.join([("a",wave(256),None),("b",wave(320),None)])
        for active, ticks in (((),26), (("b",),22)):
            x, picks = resident_handoff.bind(base, ("b",), active=active)
            self.assertEqual(x.verify(x.witness), ticks)
            self.assertEqual(x.witness["1/packet.post"].end, x.witness["1/pi"].start)
            self.assertGreaterEqual(x.witness["1/join"].start, x.witness["0/use"].end)
            result = token_cpsat.solve(x, picks)
            self.assertEqual(result.ticks, 22)
            self.assertTrue(result.choices["handoff","b"])

    def test_admission_and_aliases(self):
        for dst, owner in ((272, None), (320, "a")):
            x = whole_token.join([("a",wave(256),None),("b",wave(dst),owner)])
            with self.assertRaises(ValueError):
                resident_handoff.bind(x, ("b",))

    def test_data_dependent_lowering(self):
        def group(role, n):
            return dict(layer=2, role=role, packets=[dict(source=4096)]*n,
                        actions=[[0,"PI_ISSUE",0,0], [0,"PI_JOIN_RESTORE",0,0],
                                 [n-1,"RELEASE",0,(n-1)%2]])
        dense = dict(waves=[group("q",6),group("k",3),group("v",2)])
        row = (2,0,1,5,0,4096,0)
        self.assertEqual(records(dense), {(2,"k"):row})
        self.assertEqual(validate(dense, [list(row)]), {row})
        for invalid in ([row,row], [(*row[:-2],8192,0)], [(*row[:-1],1)],
                        [(2,0,1,5,False,4096,0)], None):
            with self.assertRaises(ValueError):
                validate(dense, invalid)
        dense["waves"][1]["actions"][1][3] = 1
        with self.assertRaises(ValueError):
            records(dense)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
