"""Exercise V6PA clock closure, last-query elision and seam indexing."""
from itertools import product
from unittest import TestCase

from . import v6_position_price as price
from . import v6_projection as projection
from .test_v6_projection import fixture


def packet():
    cases=[]
    for i,(pos,q,arm) in enumerate(product(price.POSITIONS,(1,0),"rhfssfhr")):
        layers=[]
        for j in range(12):
            build=int(j==0 or arm=="r")
            query=int(j<11 or q)
            phase=3+12*build
            rotate=8+query*4+pos
            layers.append(dict(id=i,layer=j,q=query,build=build,start=2**32-2,
                               phase=phase-2,end=phase+rotate-2,phase_count=phase,
                               rotate_append=rotate,wall=phase+rotate))
        cases.append(dict(id=i,pos=pos,lastq=q,arm=arm,layers=layers,q_bad=0,kv_bad=0,
                          phase_bad=0,guard_bad=0,ok=1,
                          **{k:sum(t[k] for t in layers) for k in price.FIELDS}))
    return dict(status="complete",evidence="physical-capture",target=price.TARGET,
                state=price.TARGET,rom_zhash=price.ROM,readback_verified=True,
                sram_before="abc",sram_after="abc",result=dict(timing_usable=True,cases=cases))


def clock():
    kv=price.kv
    reader=dict(evidence="MEASURED-PHYS",rom_zhash=kv.TILE_ROM,hz=price.HZ,
                curves=dict(t={str(n):dict(wall=100+n) for n in kv.LIVE}),
                diag={str(n):dict(t=dict(qk=4,soft=1,av=3)) for n in kv.DIAG})
    return price.clock(price.score(packet()),reader,"t")


class PositionTests(TestCase):
    def test_raw_clock_and_phase_build(self):
        table=price.score(packet())
        self.assertEqual(table["metrics"]["layers"],960)
        self.assertEqual(table["metrics"]["p64_q1_r_minus_h"],11*12)
        for key in ("build","q","phase","end","start","wall"):
            r=packet()
            r["result"]["cases"][0]["layers"][1][key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):
                price.score(r)
        for key in ("readback_verified","sram_after","rom_zhash"):
            r=packet()
            r[key]=None
            with self.assertRaises(ValueError):
                price.score(r)

    def test_skip_q_and_seam(self):
        c=clock()
        insert,attn=price.window(c,11,62,3,1)
        self.assertEqual(insert,(3+8+62)+(3+8+63)+(3+12+64))
        self.assertEqual(sum(attn),165)
        self.assertEqual(price.window(c,11,62,2,0),((11+62)+(11+63),(0,0,0)))
        self.assertEqual(price.window(c,0,0,1,1)[0],27)
        self.assertEqual(price.window(c,1,1,1,1)[0],46)
        self.assertEqual(price.window(c,1,127,1,1)[0],142)
        self.assertEqual(sum(price.window(c,1,63,2,2)[1]),164+165)
        for args in ((11,127,2,1),(12,1,1,1),(1,1,3,1),(0,None,1,1)):
            with self.assertRaises(ValueError):
                price.window(c,*args)

    def test_calendar_replaces_legacy_debits(self):
        cal=dict(fixture(),kv_clock=clock())
        host=dict(norm=2,rope_and_kv=999999,residual_norm=1,router=10)
        for rows,queries in ((3,1),(3,0),(1,1)):
            c=projection.projection(cal,11,lambda size:(12,size//4,4),rows,queries,
                    [999*queries]*3,host,start_pos=62,emit=True)
            insert,attn=price.window(cal["kv_clock"],11,62,rows,queries)
            self.assertEqual(c["wall"]["rope_and_kv"],insert)
            self.assertEqual(tuple(c["wall"][k] for k in projection.CLOCKS),attn)
            self.assertEqual(c["count"],sum(c["wall"].values()))
            spans=[s for s in c["spans"] if "grouped attention" in s[-1]]
            self.assertEqual(sum(s[1]-s[0] for s in spans),sum(attn))
            self.assertEqual(len(spans),int(queries>0))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.127
