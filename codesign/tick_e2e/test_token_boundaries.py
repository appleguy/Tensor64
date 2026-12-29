"""Verify resource bounds against tiny exact solves using the same Tick IR."""
from types import SimpleNamespace as NS
from unittest import TestCase
from codesign.tick_e2e import whole_token, token_cpsat
from codesign.tick_e2e.event_ir import Graph, Event
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.verify_schedule import Interval
from codesign.tick_e2e.workload import ModelWorkload
from codesign.tick_e2e.token_boundaries import report, _floor


def plan(sd=False):
    tasks = (("post","cpu",1), ("pi","pi",4), ("join","cpu",1), ("use","rsp",7))
    if sd:
        tasks = (("read","sd",5),) + tasks
    events, prices, witness = [], {}, {}
    at = 0
    for name, resource, n in tasks:
        pred = (events[-1].id,) if events else ()
        events.append(Event(name,name,pred,(resource,),"test",name))
        prices[name] = Quantity(n,"cp0_tick","synthetic","test")
        witness[name] = Interval(at,at+n)
        at += n
    tx = NS(mode="fill" if sd else "cart_hit",consumers=("use",),id="packet",
            events={"pi_join":"join","ram_ready":"join"})
    return NS(graph=Graph(tuple(events),complete=True),event_prices=prices,witness=witness,
              traffic=NS(sd_calls=int(sd)),transfers=(tx,),bindings={},reservations=(),
              result=NS(makespan=at))


class TestBoundaries(TestCase):
    def test_known_lookahead_and_exact_solve(self):
        pairs = [("a",plan(),None),("b",plan(),None)]
        x = whole_token.join(pairs)
        y = whole_token.join(pairs,advance={"b"})
        r = report(x)
        self.assertEqual(r["incumbent"],26)
        self.assertEqual(r["span_reduction"],{"a":0,"b":5})
        for key, graph in (("closed",x),("resident",y)):
            for order in (True,False):
                cp = token_cpsat.solve(graph,fixed_order=order)
                bound = r["rows"][key+("_fixed" if order else "_free")]["floor"]
                self.assertEqual(cp.status,"OPTIMAL")
                self.assertEqual(cp.ticks,bound)
        with self.assertRaises(ValueError):
            report(y)

    def test_router_ack_and_sd_fence(self):
        x = whole_token.join([("router",plan(),None),("miss",plan(True),"router")])
        r = report(x)
        self.assertFalse(r["eligible"])
        self.assertEqual(r["rows"]["outer_free"]["max_gain"],0)
        y = whole_token.join([("other",plan(),None),("known",plan(True),None)])
        s = report(y)
        self.assertFalse(s["eligible"])
        self.assertGreater(s["rows"]["outer_free"]["max_gain"],0)

    def test_shared_switch_relaxation(self):
        # Serial issues after USE. Early issues before USE. Both joins must
        # wait for USE, so even relaxing all order choices retains that edge.
        tasks = [("use",7,"rsp"), ("ready",1,"cpu"), ("arm",1,"cpu"),
                 ("pi",3,"pi"), ("join",1,"cpu")]
        events, prices, stamp = [], {}, {}
        at = 0
        for k,n,r in tasks:
            pred = (events[-1].id,) if events else ()
            events.append(Event(k,k,pred,(r,),"test",k))
            prices[k] = Quantity(n,"cp0_tick","synthetic","switch")
            stamp[k] = Interval(at,at+n)
            at += n
        model = ModelWorkload(Graph(tuple(events),complete=True),prices,"switch",{})
        x = whole_token.Joined(model,stamp,(),{},(),(),{},{})
        sw = token_cpsat.Switch(("shape",1), (("use","ready"),),
                                (("arm","use"),("use","join")),False,(("arm","pi"),))
        r = _floor(x,fixed=False,switches=(sw,))
        cp = token_cpsat.solve(x,[sw],fixed_order=False)
        self.assertEqual((r["floor"],cp.ticks),(8,10))

    def test_competing_resource_work(self):
        tasks = tuple(Event(k,k,(),("cpu",),"test",k) for k in ("a","b"))
        m = ModelWorkload(Graph(tasks,complete=True),
                          {e.id:Quantity(5,"cp0_tick","synthetic","test") for e in tasks},"cpu",{})
        x = whole_token.Joined(m,{"a":Interval(0,5),"b":Interval(5,10)},(),{},(),(),{},{})
        r = _floor(x,fixed=False)
        self.assertEqual((r["path"],r["floor"]),(5,10))


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
