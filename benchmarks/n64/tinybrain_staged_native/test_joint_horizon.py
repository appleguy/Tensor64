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
    def test_cpu_contact_description_changes_selected_placement(self):
        from unittest.mock import patch
        from codesign.tick_e2e.linked_contacts import LinkedContacts, UnknownAccess
        first, second = stages()
        geometry = replace(first.precision.geometry, d_sets=64)
        def landing(wave, plan, detail):
            tick = plan.witness["cmd0.use"].start
            yield Access(tick, tick+1, "R", wave.grants["rdram"].windows[0][0], 4)
        pair = (replace(first, publish=(), precision=replace(first.precision,geometry=geometry,trace=landing)),
                replace(second, finish=(), precision=replace(second.precision,geometry=geometry,trace=lambda *_: ())))
        visit = dict(tick=-1, op="R", region="state", offset=0, size=4)
        interval = dict(anchor="before_use", packet=0, contacts=[visit])
        packets = [[r.band.id, r.band.pi_bytes] for r in first.wave.requests]
        spec = dict(link_id="abc", regions=[["state",dict(base="state",size=4)]],
                    stages=[dict(index=i,packets=packets,intervals=[interval]) for i in (0,1)])
        address = A + geometry.d_sets*geometry.d_line*16
        recipe = LinkedContacts.from_document(spec)
        with patch("subprocess.check_output",return_value="abc link.nm"), \
             patch.object(Path,"read_text",return_value=f"{address:x} 00000004 b state"):
            bound = recipe.bind(pair, Path("link.nm"))
            with self.assertRaises(UnknownAccess):
                replace(recipe,link_id="def").bind(pair, Path("link.nm"))
        plain = select_horizon(pair,orders=((False,False),))
        chosen = select_horizon(bound,orders=((False,False),))
        self.assertEqual(plain.state.layout, ((A,A+512),))
        self.assertEqual(chosen.state.layout, ((B,B+512),))
        self.assertEqual(plain.state.elapsed, chosen.state.elapsed)

    def test_timeout_reconstructs_the_selected_layout_own_solve(self):
        from unittest.mock import patch
        from codesign.tick_e2e import joint_horizon as hz
        solve = hz.jp.variants
        def fallback(wave, homes, programs, spec, **kwargs):
            label = spec.layouts[0][0]
            return [(w, replace(p, candidates_unknown=1), dict(d, solved_for=label), row, trace)
                    for w, p, d, row, trace in solve(wave, homes, programs, spec, **kwargs)]
        with patch.object(hz.jp, "variants", fallback):
            result = select_horizon(stages(), orders=((True,True),(False,False)),
                                    limit=4, share_dense=True)
        winner = result.audit["rows"][result.audit["index"]]["label"]
        self.assertEqual(winner, "A")
        self.assertEqual([d["solved_for"] for _, _, d in result.waves], [winner]*2)

    def test_shared_dense_keeps_real_addresses_and_traversal_order(self):
        from unittest.mock import patch
        from codesign.tick_e2e import joint_horizon as hz
        steps = stages()
        orders = ((True, True), (False, False))
        for limit in (2, 4):
            options = dict(orders=orders, limit=limit)
            reference = select_horizon(steps, **options)
            with patch.object(hz, "_relocate", wraps=hz._relocate) as move:
                shared = select_horizon(steps, share_dense=True, **options)
                self.assertEqual(move.called, limit == 4)
            self.assertEqual(reference.audit, shared.audit)
            self.assertEqual(reference.state, shared.state)
            for (_, old, _), (_, new, _) in zip(reference.waves, shared.waves, strict=True):
                self.assertEqual(old.reservations, new.reservations)
                self.assertEqual(old.bindings, new.bindings)

    def test_generated_attention_orders_reach_every_role(self):
        import joint_precision_v8 as reader
        templates = Path(__file__).with_name("attention_actions.inc").read_text()
        head = Path(__file__).with_name("joint_actions.inc").read_text()
        base = 0x80081000
        doc = dict(schema="tick-precision-v1",model="V6",revision=reader.REVISION,
                   image=reader.PACKED_HASH,status="link_candidate",
                   homes={reader.ARENA:[base,base+reader.EXTENT],
                          reader.LANDING:[base+704,base+704+reader.CAPACITY]},
                   actions=reader.actions_from(head,reader.ACTION_NAME))
        for role in reader.ATTENTION_ROLES:
            key = role+"_actions"
            serial = reader.actions_from(templates,f"jg_{role}_serial")
            doc[key] = serial
            loaded = reader.bind_plan(json.loads(json.dumps(doc)),head,templates)
            self.assertEqual(loaded.offset,704)
            updated = reader.attention_source(templates,loaded)
            for other in reader.ATTENTION_ROLES:
                name = f"jg_{other}_early"
                expected = serial if role == other else reader.actions_from(templates,name)
                self.assertEqual(expected,reader.actions_from(updated,name))
            doc[key] = serial[:-1]
            with self.assertRaises(ValueError):
                reader.bind_plan(json.loads(json.dumps(doc)),head,templates)
            del doc[key]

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


def compare_attention_hosts(*paths):
    """Compare two selected Q/K programs against the emitted controller callbacks."""
    import joint_precision_v8 as reader
    templates = Path(__file__).with_name("attention_actions.inc").read_text()
    head = Path(__file__).with_name("joint_actions.inc").read_text()
    observations = []
    for plan,log in zip(paths[::2], paths[1::2], strict=True):
        selected = reader.load(plan,head,templates)
        source = reader.attention_source(templates,selected)
        streams = [reader.actions_from(source,f"jg_{r}_early") for r in reader.ATTENTION_ROLES]
        ahead = sum(a[1]=="PI_JOIN_RESTORE" and b[1]=="PI_ISSUE"
                    for rows in streams for a,b in zip(rows,rows[1:]))
        packets = sum(len(rows)//4 for rows in streams)
        complete,marker,faults = log.read_text().partition("COMPLETE")
        assert marker and all(phrase in faults for phrase in
                              ("PI fault retained","fold fault retained","STOP and cap passed"))
        lines = complete.splitlines()
        counts = [dict((k,int(v)) for k,v in (part.split("=") for part in row.split(",")[2:]))
                  for row in lines if row.startswith("HOST,ATPI,")]
        assert len(counts)==4 and not counts[0]["overlap"]
        for phase in counts[1:]:
            layers,remainder = divmod(phase["matrices"],len(streams))
            assert not remainder and layers>0
            assert phase["overlap"]==layers*ahead
            assert all(phase[k]==layers*packets for k in ("pi","join","use","release"))
        ordered = tuple(tuple(row for row in lines if row.startswith(tag+","))
                        for tag in ("SD","PI","DST","USE","HOME"))
        assert all(ordered) and all(int(row.split(",")[-1])==selected.offset for row in ordered[-1])
        observations.append((ordered,counts[1]["overlap"]))
    (left,a),(right,b) = observations
    assert left==right and a!=b
    print("matched SD, PI, destinations, uses, second buffer",tuple(map(len,left)),
          "early PI per warm step",a,b)


if __name__=="__main__":
    import sys
    if sys.argv[1:2]==["--compare-hosts"]:
        compare_attention_hosts(*map(Path,sys.argv[2:]))
    else:
        unittest.main(verbosity=2)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
