"""Synthetic cold cursors with a different shape, timing and user fanout."""
from dataclasses import replace
from unittest import TestCase

from . import joint_residency as jr, whole_split as split
from .event_ir import Event, Graph
from .joint_guest import Wave
from .test_joint_residency import ticks
from .workload import ModelWorkload


def grant(*windows):
    return jr.Grant(windows, align=64, guard_before=0, guard_after=0)


def task(name, first, count, start, *, users=2, sd=4, pi=20, cost=7):
    events = [Event("entry","entry",(),(),name), Event("route","route",("entry",),(),name)]
    prices, requests, homes, windows = {}, [], [], []
    prev = "route"
    for i in range(start, start+count):
        key = f"packet{i}"
        b = jr.Band(key, "tiny", 0, None, name, 3*i, i*1024, 500+i*2, 2, 1024, 978)
        uses = tuple(f"{key}.use{j}" for j in range(users))
        for use in uses:
            events.append(Event(use,"fold",(prev,),("rsp",),name,use))
            prices[use] = ticks(cost)
            prev = use
        requests.append(jr.Request(key,b,"route",uses,ticks(sd),ticks(pi),ticks(2)))
        addr = 0x10200000 + i*1024
        windows.append((addr,addr+1024))
        homes.append(("cart",key,addr))
    events.append(Event("done","done",(prev,),(),name))
    model = ModelWorkload(Graph(tuple(events),complete=True),prices,name,{})
    keys = tuple(r.id for r in requests)
    policy = jr.Policy(mode="fixed",keep=tuple(("cart",k) for k in keys),
                       fixed_addresses=tuple(homes),groups=(keys,))
    grants = {"cart":grant(*windows),"rdram":grant((0x80010000,0x80010800))}
    return name,first,Wave(model,tuple(requests),grants,(),policy,
                           frozenset(keys[1:]),{k:ticks(2) for k in keys})


class JointCold(TestCase):
    def setUp(self):
        self.rows = [task("a",0,3,0), task("a",3,2,3), task("b",0,2,5)]
        self.links = [("a","b")]
        self.second = grant((0x80020000,0x80020800))

    def test_scope_and_fallback(self):
        x = split.joint(self.rows, links=self.links, seconds=0)
        self.assertEqual((x["status"],x["runs"],x["savings"]), ("UNKNOWN",[],0))
        self.assertEqual(x["early_sd"],4)
        self.assertEqual(x["ticks"],x["control"])
        self.assertEqual([c["count"] for c in x["chunks"]],[3,2,2])
        self.assertFalse(split.joint(self.rows,cart_states=3)["runs"])
        y = split.joint(self.rows)
        self.assertEqual([r["count"] for r in y["runs"]],[5,2])
        self.assertEqual(y["early_sd"],5)
        z = split.joint(self.rows,links=self.links)
        run, = z["runs"]
        actions = run["actions"]
        self.assertEqual(split.check(actions,7),6)
        self.assertEqual(z["savings"],8)
        self.assertEqual(z["ticks"],7*(2+4+20+2+14)-6*4)
        for j in (3,5):
            self.assertLess(actions.index([j,"SD_ISSUE",j,0]), actions.index([j-1,"USE",j-1,0]))
            self.assertGreater(actions.index([j,"SD_READY",j,0]),actions.index([j-1,"RELEASE",j-1,0]))

    def test_two_destinations(self):
        x = split.joint(self.rows,links=self.links,second=self.second)
        run, = x["runs"]
        a = run["actions"]
        self.assertEqual(x["abi"],"split-run-2")
        self.assertEqual(x["ticks"],7*(2+4+20+2+14)-6*14)
        for i in range(1,7):
            self.assertLess(a.index([i,"PI_ISSUE",i,i%2]),a.index([i-1,"USE",i-1,(i-1)%2]))
            self.assertGreater(a.index([i,"PI_JOIN_RESTORE",i,i%2]),a.index([i-1,"RELEASE",i-1,(i-1)%2]))
        with self.assertRaises(ValueError):
            split.check(a,7)

    def test_adversarial(self):
        for rows, options in [
            (self.rows,dict(links=[("b","a")])),
            (self.rows,dict(second=self.rows[0][2].grants["rdram"])),
            (self.rows,dict(second=grant((0x80030000,0x80030200)))),
            (self.rows[:1]+[task("a",3,2,1)],{}),
            (self.rows[:1]+[task("a",4,2,3)],{}),
        ]:
            with self.assertRaises(ValueError):
                split.joint(rows,**options)
        runs = split._runs(self.rows,self.links,32)
        token,_,packets,_ = split._joint_graph(self.rows,runs,None)
        self.assertEqual({r.release for r in token.reservations if r.space=="cart"},
                         {packets[-1][0]["cart_release"]})
        ev,_,_,_ = packets[0]
        for key, other in [(ev["ram_release"], "0/packet0.use1"),
                           (packets[1][2],ev["pi_join"])]:
            t = token.witness[key]
            start = token.witness[other].end-1
            with self.assertRaises(ValueError):
                token.verify({**token.witness,key:replace(t,start=start,end=start+t.end-t.start)})


# Codex GPT-6 · 01a2c56d-0e0d-7340-9234-57716adac88c · trial-r79.1
