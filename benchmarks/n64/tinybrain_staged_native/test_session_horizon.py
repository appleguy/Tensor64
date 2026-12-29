"""Smaller geometry, wrap, dirty aliases, retention, and price crossover."""
from dataclasses import replace
import unittest
from codesign.tick_e2e import joint_horizon as hz, joint_session as js
from codesign.tick_e2e.horizon_verify import verify
from codesign.tick_e2e.joint_ring import Ring
from codesign.tick_e2e.joint_homes import Home,Program
from test_joint_horizon import stages,A,X
from joint_v8 import grant,workload


def small():
    s=stages()[0]
    spec=replace(s.precision,layouts=(s.precision.layouts[0],),trace=lambda w,p,d:())
    s=replace(s,precision=spec,homes=s.homes+(Home('native',X+512,512,(X+512,)),),publish=())
    r=Ring((0x20000,0x21000),(0x30000,0x30030),16,4,2,10,2,700,0,True,split_pi=True)
    pages=grant([(0x20080,0x20280),(0x20480,0x20680)])
    scratch=(0x20000,0x20300)
    life=js.Lifetime(r,pages,scratch,300,10000)
    w=s.wave
    base=replace(w,carry=(),policy=replace(w.policy,keep=()))
    roll=replace(s,wave=replace(base,ring=r,eligible=frozenset(t.id for t in w.requests[1:]),
                      grants={**w.grants,'cart':pages}))
    one=w.requests[:1]
    model=workload("single",one,{'cmd0.use':w.model.event_prices['cmd0.use']},{})
    fixed=replace(s,programs=(Program("fixed",(),(),((),)),),fixed_home='native',
                  allow_early=False,wave=replace(base,model=model,requests=one,setup={'cmd0':w.setup['cmd0']},
                   grants={'cart':grant([scratch]),'rdram':grant([(X+512,X+1024)])}))
    return (roll,fixed,replace(s,after=(hz.Fence("fold",9),)),roll,s), life


def solve(steps,options):
    return hz.select_horizon(steps,lifetimes=options,orders=(tuple(s.allow_early for s in steps),),limit=len(options))


class LifetimeTests(unittest.TestCase):
    def test_policy_follows_checked_cost_change(self):
        from token_session import compile_pair
        steps,life=small()
        control=solve(steps,(None,))
        for extra,mode,ordinary in ((0,'handback','singleton'),(2000,'batch','direct')):
            selected=solve(steps,(None,replace(life,singleton_delta=extra)))
            pair=compile_pair('demo',life.ring.depth,control,selected)
            self.assertEqual(pair['control']['lifetime'],'batch')
            self.assertEqual(pair['selected']['lifetime'],mode)
            self.assertEqual(pair['selected']['ordinary'],ordinary)
            self.assertEqual(pair['selected']['credits'],2)
            with self.assertRaises(ValueError):
                compile_pair('demo',1,control,selected)

    def test_price(self):
        steps,life=small()
        for delta,index in ((0,1),(2000,0)):
            opt=(None,replace(life,singleton_delta=delta))
            result=solve(steps,opt)
            self.assertEqual(result.audit['index'],index)
            self.assertTrue(verify(steps,result,lifetimes=opt))
            if index:
                receipts=result.state.drains
                self.assertEqual([e.posted for e in receipts],[4,5,5,9,9])
                self.assertEqual(receipts[1].guards,(0x2007c,))
                self.assertTrue(any(e.renew for e in receipts))
                self.assertEqual(result.waves[3][2]['actions'][0][2],0)
                self.assertEqual(result.waves[3][0].ring.first,5)
                for i,data in [(1,dict(guards=())),(2,dict(posted=6)),(4,dict(shutdown=0)),(0,dict(renew=()))]:
                    changed=receipts[:i]+(replace(receipts[i],**data),)+receipts[i+1:]
                    with self.assertRaises(ValueError):
                        verify(steps,replace(result,state=replace(result.state,drains=changed)),lifetimes=opt)

    def test_late_and_closed(self):
        steps,life=small()
        late=replace(life,open_at=2)
        opt=(None,replace(life,singleton_delta=2000),late)
        # Tie between two closed groups and opening late after one paid batch.
        r=solve(steps,opt)
        self.assertEqual(r.audit["index"],0)
        self.assertEqual(r.audit["rows"][2]["delta"],0)
        r=solve(steps,(late,))
        self.assertEqual([x.posted for x in r.state.drains],[0,4,4])
        with self.assertRaises(ValueError):
            verify(steps,r)
        with self.assertRaises(ValueError):
            solve(steps,(replace(life,open_at=len(steps)),))

    def test_illegal(self):
        steps,life=small()
        for bad in (replace(life,expiry=350),replace(life,scratch=(0x20000,0x20310)),
                    replace(life,ring=replace(life.ring,depth=1))):
            with self.assertRaises(ValueError):
                solve(steps,(bad,))
        with self.assertRaises(ValueError):
            replace(life,scratch=(0x20000,0x20280))
        with self.assertRaises(ValueError):
            solve((steps[0],replace(steps[1],exclusions=(("cart",0x30000,0x30010),))),(life,))

if __name__=='__main__':
    unittest.main()
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
