"""Small conditional grants exercise actual guest, horizon and independent replay."""
from dataclasses import replace
import unittest
import homes_g3 as g
from codesign.tick_e2e import joint_guest as j, joint_horizon as h, joint_ring as r
from codesign.tick_e2e import joint_precision as jp, joint_residency as jr
from codesign.tick_e2e.joint_homes import Program
from codesign.tick_e2e.horizon_verify import verify

A=0x80002000
B=A+64

def sample():
    w=g.fixture()
    source=tuple(replace(x,sd=g.ticks(180)) for x in w.requests)
    cart=g.grant([(0x10000+i*1024,0x10200+i*1024) for i in range(3)])
    return replace(w,requests=source,grants={**w.grants,"cart":cart},carry=(),
                   policy=jr.Policy(mode="fixed"),eligible=frozenset(x.id for x in source[1:]),
                   ring=r.Ring((0xff00,0x11000),(0x20000,0x20100),32,8,3,8,2,100,0,True))


def stage(w):
    def trace(w,p,d):
        lo=w.grants["rdram"].windows[0][0]
        for t in p.transfers:
            pi=p.witness[t.events["pi_issue"]]
            yield jp.Access(pi.start,pi.end,"PI",lo,512)
            first=p.witness[t.consumers[0]].start
            for i,addr in enumerate((lo,A+8192,lo)):
                yield jp.Access(first+i,first+i+1,"R",addr,4)
    spec=jp.Precision(jp.Geometry(0x80000000,2,1<<18,1024,32,256,16,512),
         ((A,B+512),),(("a",((A,A+512),)),("b",((B,B+512),))),trace,
         {"wall":1,"D_miss":2},0.5,((0,0),))
    return h.Stage(w,(),(Program("fixed",(),(),((),)*len(w.requests)),),spec,continue_after=True)


class Ring(unittest.TestCase):
    def test_sessions(self):
        s=stage(sample())
        x=h.select_horizon([s]*3)
        self.assertEqual([w.ring.first for w,_,_ in x.waves],[0,4,8])
        self.assertEqual([d["actions"][0][2] for _,_,d in x.waves],[0,1,2])
        self.assertEqual(x.state.layout,((B,B+512),))
        self.assertEqual(x.state.elapsed+216,h.select_horizon([replace(s,continue_after=False)]*3).state.elapsed)
        self.assertTrue(verify([s]*3,x))
        w,p,d=x.waves[1]
        changed=replace(w,ring=replace(w.ring,first=1))
        with self.assertRaises(ValueError):
            verify([s]*3,replace(x,waves=(x.waves[0],(changed,p,d),x.waves[-1])))

    def test_changed_price_and_grant(self):
        w=sample()
        for depth,price,expected in ((3,0,3),(2,0,2),(1,0,1),(3,500,1)):
            s=stage(replace(w,ring=replace(w.ring,depth=depth,shared_penalty=price)))
            x=h.select_horizon([s])
            a,b,d=x.waves[0]
            self.assertEqual(r.verify(a,b,d["actions"]),expected)
            self.assertEqual(d["actions"][expected][1],"SD_READY")
        fallback=h.select_horizon([s],limit=1)
        self.assertTrue(fallback.audit["truncated"])
        self.assertEqual(fallback.waves[0][2]["actions"][1][1],"SD_READY")
        frozen=replace(s,precision=replace(s.precision,seconds=0))
        expired=h.select_horizon([frozen])
        self.assertEqual((expired.audit["status"],expired.audit["index"]),("UNKNOWN",0))

    def test_faults(self):
        w=sample()
        p,_,_=j.plan(w,refine=False)
        actions=j.emit(w,p)
        for idx in (0,3,4,5,6,7,len(actions)-1):
            with self.assertRaises(ValueError):
                r.verify(w,p,actions[:idx]+actions[idx+1:])
        with self.assertRaises(ValueError):
            r.verify(w,p,actions[:7]+[actions[8],actions[7]]+actions[9:])
        with self.assertRaises(ValueError):
            j.emit(replace(w,ring=replace(w.ring,first=24,close=False)),p)
        with self.assertRaises(ValueError):
            j.emit(replace(w,ring=None),p)
        with self.assertRaises(h.Conflict):
            h.select_horizon([replace(stage(w),exclusions=(("cart",0xfffc,0x10000),))])
        corrupt=replace(p,graph=replace(p.graph,leases=p.graph.leases[:-1]))
        with self.assertRaises(ValueError):
            j.emit(w,corrupt)
        for wrong in (dict(depth=4),dict(descriptor=(0x20000,0x20060)),
                      dict(guard=300),dict(descriptor=(0x10000,0x10100))):
            with self.assertRaises(ValueError):
                j.plan(replace(w,ring=replace(w.ring,**wrong)),refine=False)
        with self.assertRaises(ValueError):
            j.plan(replace(w,requests=(replace(w.requests[0],known_after="future"),*w.requests[1:])),refine=False)

    def test_catalog_fence_and_reuse(self):
        prev=h.select_horizon([stage(g.fixture())])
        with self.assertRaises(h.Conflict):
            h.select_horizon([stage(sample())],prefix=prev.state)
        w=sample()
        remote=replace(w.grants["cart"],windows=tuple((a+0x2000,b+0x2000) for a,b in w.grants["cart"].windows))
        s=stage(replace(w,grants={**w.grants,"cart":remote},ring=replace(w.ring,aperture=(0x11000,0x13000))))
        mixed=h.select_horizon([stage(g.fixture()),s,stage(g.fixture())])
        self.assertEqual(mixed.state.catalog,prev.state.catalog)

if __name__=="__main__":
    unittest.main()
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
