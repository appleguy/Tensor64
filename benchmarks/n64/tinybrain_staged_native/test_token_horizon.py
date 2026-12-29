"""Regression checks for closed CPU handoffs, action profiles and drains."""
import unittest
from dataclasses import replace
from test_joint_horizon import stages,Y
from codesign.tick_e2e import joint_horizon as hz
from codesign.tick_e2e.horizon_verify import verify
from codesign.tick_e2e.joint_precision import Access
from codesign.tick_e2e.joint_homes import Page,Program,page_actions
from codesign.tick_e2e.imem_paging import Window


class TokenHorizon(unittest.TestCase):
    def setUp(self):
        self.s=replace(stages()[0],publish=(hz.Hold("query",Y,Y+4,("attention",)),))
        self.consume=hz.Fence("attention",4,(Access(0,2,"R",Y,4),Access(2,4,"W",Y,4)),
                              ("query",),(hz.Hold("mix",Y,Y+4,("project",)),))

    def test_closed_fence_and_replay(self):
        s=replace(self.s,after=(self.consume,))
        r=hz.select_horizon([s],orders=((False,),))
        self.assertEqual(r.state.pending,self.consume.publish)
        self.assertEqual(r.state.elapsed,r.waves[0][1].result.makespan+4)
        self.assertEqual(r.audit["rows"][0]["issues"],(False,))
        self.assertTrue(verify([s],r))
        for f in (replace(self.consume,finish=()),replace(self.consume,duration=3),
                  replace(self.consume,name="wrong")):
            with self.assertRaises(ValueError):
                verify([replace(s,after=(f,))],r)

    def test_conflict(self):
        for f in (replace(self.consume,finish=()),replace(self.consume,duration=1),
                  replace(self.consume,finish=("missing",)),replace(self.consume,name="other")):
            with self.assertRaises(ValueError):
                hz.select_horizon([replace(self.s,after=(f,))])
        with self.assertRaises(ValueError):
            hz.select_horizon([self.s],orders=((True,False),))

    def test_closed_scratch(self):
        with self.assertRaises(ValueError):
            hz.select_horizon([replace(self.s,allow_early=False,fixed_home="out")])

    def test_drain_forces_reload(self):
        pg=Page("p","source",128,"low",0)
        prog=Program("linked",(Window("low",0,2048),),(pg,),(("p",),)*4,
                     drains=((2,"low"),(4,"low")))
        self.assertEqual([a["load"] for a in page_actions(prog)],[True,False,True,False])
        s=replace(self.s,programs=(prog,),prepaid=True)
        result=hz.select_horizon([s])
        self.assertFalse(result.state.pages)
        self.assertTrue(verify([s],result))
        with self.assertRaises(ValueError):
            verify([replace(s,programs=(replace(prog,drains=()),))],result)

if __name__=="__main__":
    unittest.main()
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
