"""Exercise V6 cache contacts without solving, linking or accessing the device."""
from types import SimpleNamespace as NS
import unittest

from codesign.tick_e2e import joint_horizon as hz
from codesign.tick_e2e.joint_precision import Geometry, Access
from codesign.tick_e2e.precision_check import check
from scale_cache import PACKETS
from token_v6 import bind_dense_cache, cpu, tiled, _after_experts, capture_dense, replay_dense


BASE = 0x80000000
G = Geometry(BASE, 8, 1 << 20, 2048, 32, 512, 16, 512)
SCORES = BASE+0x40000
NM = dict(buffer=(BASE, BASE+65536), head_scores=(SCORES, SCORES+3328),
          tile=(BASE+0x50000, BASE+0x60000))


def fixture(role, shapes, slots, *, mode=4, offset=0, layer=0):
    layout = ((BASE, BASE+65536), (BASE+0x10000+offset, BASE+0x20000+offset))
    reservations, transfers, witness, bindings = [], [], {}, {}
    for i, (key, slot) in enumerate(zip(shapes, slots, strict=True)):
        shape = PACKETS[key]
        start = 100*i
        post = start-30 if i and slots[i-1]!=slot else start
        name = str(i)
        witness[name+".post"] = NS(start=post, end=post+2)
        witness[name+".pi"] = NS(start=post+2, end=start+4)
        witness[name+".use"] = NS(start=start+4, end=start+94)
        witness[name+".release"] = NS(start=start+94, end=start+95)
        band = NS(layer=layer, role=role, row=0, valid_bytes=shape["valid"], pi_bytes=shape["backing"])
        reservations.append(NS(id=name, address=layout[slot][0], acquire=name+".pi", range=layout[slot]))
        transfers.append(NS(id=name, ram=name, band=band, mode="hit", consumers=(name+".use",),
                            events=dict(pi_issue=name+".pi", ram_release=name+".release")))
        bindings[name+".use"] = dict(rows=shape["rows"], ordered_reduce=(i+1)%8==0 or i+1==len(shapes))
    w = NS(grants={"rdram": NS(windows=layout)}, ring=None, requests=transfers,
           model=NS(bindings=bindings), carry=())
    plan = NS(witness=witness, transfers=transfers, reservations=reservations,
              result=NS(makespan=start+95), traffic=NS(sd_calls=0), next_carry=())
    out = SCORES if role=="head" else NM["tile"][0]
    roles = dict(down=dict(valid_bytes=26880,padded_bytes=27136))
    token = NS(nm=NM, shapes=PACKETS, out={role:out}, doc=dict(expert_layers=[dict(roles=roles)]))
    after = (cpu("drain.head"),cpu("terminal")) if role=="head" else ()
    program = NS(name="stub", windows=(), pages=(), drains=())
    step = hz.Stage(w, (), (program,), hz.jp.Precision(G, (), (), None, {}, 0, ()), after=after)
    step = bind_dense_cache(token, step, mode)
    detail = dict(visits=[])
    row = dict(windows=layout, wall=plan.result.makespan)
    static = tuple(step.precision.trace(w,plan,detail))
    return step, (w,plan,detail,row,static)


def advance(stage, prev=None):
    step, candidate = stage
    return hz._advance(step,step.programs[0],candidate,prev)


class DenseCache(unittest.TestCase):
    def test_branch_and_relocation(self):
        two = advance(fixture("q", ["q4","q4"], [0,1]))
        one = advance(fixture("q", ["q4","q4"], [0,0]))
        same = fixture("v", ["v"], [1])
        for prefix in (two, one, one, two):
            nxt = advance(same,prefix)
            extra = nxt.tape[len(prefix.tape):]
            self.assertEqual(nxt.preparation, ("q4","v"))
            self.assertEqual(sum(a.op=="flush" for a in extra)==24, prefix is two)
            self.assertFalse(any(a.op=="index" for a in extra))
        for delta in (0, 0x400):
            prior = advance(fixture("v", ["v"], [1], offset=delta))
            nxt = advance(fixture("o", ["q4"], [1], offset=delta),prior)
            flush = [a for a in nxt.tape if a.op=="flush" and a.begin>=prior.elapsed]
            self.assertEqual(flush[-1].address+flush[-1].size,BASE+0x10000+delta+52224)

    def test_primary_and_expert_gap(self):
        q = fixture("q", ["q4","q4"], [0,1])
        nxt = advance(q,advance(q))
        self.assertEqual(dict(nxt.metrics)["D_index_lines"],2*512)
        later = fixture("q", ["q4","q4"], [0,1], layer=1)
        self.assertEqual(dict(advance(later,advance(q)).metrics)["D_index_lines"],2*512)
        mode3 = fixture("q", ["q4","q4"], [0,1], mode=3)
        self.assertEqual(dict(advance(mode3,advance(q)).metrics)["D_index_lines"],3*512)
        step,c = q
        self.assertLess(c[1].witness["1.post"].start,c[1].witness["0.use"].end)
        self.assertEqual(step.prepare(*c[:2],())[1],("q4","q4"))
        cold,_ = step.prepare(*c[:2],(None,None))
        self.assertEqual([x.op for x in cold],["index","index"])

    def test_head(self):
        keys = ["h"]*11+["t"]
        for mode in (3,4):
            step,c = fixture("head", keys, [0,1]*6, mode=mode)
            w,p = c[:2]
            state = advance((step,c))
            self.assertEqual(state.preparation,("h","t"))
            self.assertEqual(state.elapsed,p.result.makespan+2)
            self.assertEqual([a.size for a in state.tape if a.address==SCORES and a.op=="SP"],
                             [3328,1536])
            self.assertEqual(state.tape[-2],Access(p.result.makespan,p.result.makespan+1,"wb",SCORES,1536))
            self.assertFalse(any(a.op=="R" and a.address==SCORES for a in state.tape))
            check(G,state.tape,dict(state.metrics))
            post = p.witness["11.post"].start
            clears = [a for a in state.tape if a.begin==post and a.op=="flush"]
            self.assertEqual(len(clears),39 if mode==4 else 0)
            self.assertEqual(sum(a.address>=BASE+65536+45568 for a in clears),12 if mode==4 else 0)
            old = tuple(tiled(NM,PACKETS,SCORES)(w,p,{}))
            self.assertEqual(sum(a.op=="flush" for a in old),12)
            self.assertEqual(sum(a.op=="R" and a.address==SCORES for a in old),2)

    def test_fixed_winner(self):
        stage = fixture("q", ["q4","q4"], [0,1], layer=1)
        state = advance(stage)
        wave,plan = stage[1][:2]
        actions = [[i,"PI_ISSUE",0,i] for i in range(2)]
        winner = NS(state=state,waves=[(wave,plan,dict(actions=actions))])
        capture = capture_dense(winner)
        packet = dict(valid=PACKETS["q4"]["valid"],bytes=PACKETS["q4"]["backing"])
        rows = [dict(windows=state.layout,metrics=dict(state.metrics))]
        dense = dict(layout=state.layout,audit=dict(rows=rows,index=0),
                     waves=[dict(actions=actions,role="q",layer=1,start=0,packets=[packet]*2)])
        doc = dict(expert_layers=[dict(roles=dict(down=dict(valid_bytes=26880,padded_bytes=27136)))])
        primary = dict(actions=[])
        down = dict(actions=[[0,"PI_ISSUE",0,1]],requests=[
            dict(role="down",ram=BASE+65536,valid_bytes=26880,pi_bytes=27136)])
        def replay(miss,layout=state.layout):
            groups = [dict(row,role=name,layer=0,kind="expert")
                      for name,row in (("gate",primary),("down",down),("bypass",miss))]
            return replay_dense(capture,dense,dict(layout=layout,groups=groups),doc,BASE)
        exact = replay(down)
        self.assertEqual(exact["uncertain_layers"],[])
        self.assertLess(exact["delta"]["D_flush_lines"],0)
        partial = replay(primary)
        self.assertEqual(partial["uncertain_layers"],[0])
        self.assertEqual(partial["delta"],{})
        with self.assertRaisesRegex(ValueError,"layout"):
            replay(down,tuple(reversed(state.layout)))
        actions.append([1,"USE",0,0])
        with self.assertRaisesRegex(ValueError,"winner actions"):
            replay(down)

    def test_known_templates_and_unknown_prior(self):
        base = BASE+65536
        primary = dict(actions=[])
        down = dict(actions=[[0,"PI_ISSUE",0,1]],requests=[
            dict(role="down",ram=base,valid_bytes=26880,pi_bytes=27136)])
        for hit,miss,expected in ((down,down,"d6"), (primary,primary,"v"),
                                  (down,primary,frozenset(("q4","d6","v")))):
            groups = dict(gate=primary,down=hit,bypass=miss)
            self.assertEqual(_after_experts("v","d6",groups,base),expected)
        step,c = fixture("q", ["q4"], [1], layer=1)
        contacts,_ = step.prepare(*c[:2],("q4","q4"))
        self.assertTrue(contacts)
        self.assertTrue(all(a.op=="flush" and base<=a.address<a.address+a.size<=base+28672
                            for a in contacts))
        tags = {("D",0):(BASE//16,True)}
        self.assertEqual(hz.jp.metrics(G,contacts,cache=tags)["dirty_end"],1)
