"""Small horizon with a visible local trap, using the existing Tick diagnostic."""
import json,unittest
from dataclasses import replace
from pathlib import Path
from codesign.tick_e2e.joint_precision import Geometry,Precision,Access
from codesign.tick_e2e.joint_horizon import Stage,Hold,Conflict,select_horizon
from codesign.tick_e2e.horizon_verify import verify
from codesign.tick_e2e.joint_homes import Home,Program
import homes_g3

BASE=0x80000000
A=BASE+0x2000
B=A+64
X=BASE+0x4000
Y=X+64


def stages():
    w=homes_g3.fixture()
    spec=Precision(Geometry(BASE,8,1<<20,2048,32,512,16,512),
                   ((A,B+512),),(("A",((A,A+512),)),("B",((B,B+512),))),
                   None,{"wall":1,"D_miss":2,"writeback":1},0.5,((0,0),))
    homes=(Home("out",X,128,(X,)),)
    prog=(Program("fixed",(),(),((),)*4),)
    def first(w,p,d):
        start=p.witness["cmd0.use"].start
        yield Access(start,start+1,"W",X,4)
        yield Access(start+1,start+2,"R",Y,4)
        yield Access(start+2,start+3,"R",w.grants["rdram"].windows[0][0],4)
    def second(w,p,d):
        start=p.witness["cmd0.use"].start
        yield Access(start,start+1,"R",Y,4)
    return (Stage(w,homes,prog,replace(spec,trace=first),
                 publish=(Hold("y",Y,Y+4,("sp","fold")),)),
            Stage(w,homes,prog,replace(spec,trace=second),
                 finish=(("y","sp","cmd0.use"),("y","fold","cmd1.use"))))


class TestHorizon(unittest.TestCase):
    def test_local_trap(self):
        one,two=stages()
        local=select_horizon([one])
        frozen=select_horizon([two],prefix=local.state)
        joint=select_horizon([one,two])
        assert local.state.layout==frozen.state.layout==((B,B+512),)
        assert joint.state.layout==((A,A+512),)
        cost=lambda r:2*dict(r.state.metrics)["D_miss"]+dict(r.state.metrics).get("writeback",0)
        assert (cost(local),cost(frozen),cost(joint))==(6,8,7)
        assert joint.state.elapsed==frozen.state.elapsed
        assert dict(frozen.state.metrics)["dirty_end"]==1 and not joint.state.pending
        print("local B 6 -> 8. joint A 7. Equal wall",joint.state.elapsed)
        for k,v in (("tags",()),("rows",()),("pending",local.state.pending)):
            with self.assertRaises(ValueError):
                verify([one,two],replace(joint,state=replace(joint.state,**{k:v})))
        with self.assertRaises(ValueError):
            select_horizon([replace(two,wave=replace(two.wave,carry=two.wave.carry[:-1]))])
        with self.assertRaises(Conflict):
            select_horizon([replace(two,precision=replace(two.precision,layouts=two.precision.layouts[:1]))],
                           prefix=local.state)

    def test_last_user(self):
        one,two=stages()
        def write(w,p,d):
            end=p.witness["cmd1.use"].end
            return (Access(end-1,end,"W",Y,4),)
        unsafe=replace(two,precision=replace(two.precision,trace=write))
        with self.assertRaises(Conflict):
            select_horizon([one,unsafe])
        def boundary(w,p,d):
            end=p.witness["cmd1.use"].end
            return (Access(end,end+1,"W",Y,4),)
        safe=replace(two,precision=replace(two.precision,trace=boundary))
        assert not select_horizon([one,safe]).state.pending
        with self.assertRaises(Conflict):
            select_horizon([one,replace(safe,finish=safe.finish[:1])])
        with self.assertRaises(ValueError):
            select_horizon([one,replace(two,finish=two.finish*2)])

    def test_held_pages_cost_and_timeout(self):
        one,two=stages()
        layout=Path(homes_g3.__file__).resolve().parents[1]/"rsp_g3_paging"/"layout.json"
        gen=homes_g3.programs(json.loads(layout.read_text()))[0]
        prog=replace(gen,compute=(550,600,450,575))
        steps=[replace(s,programs=(prog,),precision=replace(s.precision,seconds=0)) for s in (one,two)]
        r=select_horizon(steps,limit=1)
        assert r.audit["status"]=="UNKNOWN" and r.audit["truncated"] and r.audit["index"]==0
        a,b=r.waves
        assert [i["load"] for i in a[2]["visits"]]==[True,False,False,False]
        assert not any(i["load"] for i in b[2]["visits"])
        assert a[1].result.makespan-b[1].result.makespan==a[2]["visits"][0]["ticks"]>0
        assert b[1].event_prices["cmd2.use"].value==450
        assert len({row["wall"] for row in r.audit["rows"]})==1

if __name__=="__main__":
    unittest.main(verbosity=2)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
