"""Ownership, hidden work and A8/A12 calibration coverage."""
from unittest import TestCase
from . import v6_projection as p
from .v6_stream_price import PINS


def fixture(impl="t"):
    body={"evidence":"MEASURED-PHYS","rom_zhash":PINS["v6-body-scale"]}
    body["details"]={k:{"prep":dict(act=20,setup=6)} for k in ("q2b10","k10b1","o")}
    body["clocks"]={k:{"s":dict(bytes=p.Q4,idle=5000,work_delta=4)} for k in body["details"]}
    rsp=impl in ("rsp","a12")
    target=impl if rsp else "q8"
    v=dict(idle=8090,work_delta=18,bytes=p.V8,act=19,setup=7)
    cal=dict(evidence="MEASURED-PHYS",rom_zhash=PINS["v6-value-"+target],
             clocks={"regular" if rsp else impl:v})
    return p.calibration(body,value=cal,impl=impl)


def calendar(layer=0,n=1,l=1,impl="t",**options):
    host=dict(norm=15,rope_and_kv=7,router=33,residual_norm=20)
    return p.projection(fixture(impl),layer,lambda size:(4,size//8,9),
            n,l,[7*l,6*l,4*l],host,emit=True,**options)


class Schedule(TestCase):
    def test_v0_lands_in_full_capacity_slot_even_without_a_hint(self):
        for layer, landing in ((0,None), (2,p.landing_part(2,p.mapping(),"u")),
                               (3,p.landing_part(3,p.mapping(),"v"))):
            result=calendar(layer,slots=4,long_first=True,landing=landing)
            labels=[name for *_,name in result["spans"] if " V0 " in name]
            self.assertTrue(labels)
            self.assertTrue(all("reserved landing 0x641f00" in name for name in labels))

    def test_scheduled_prompt_and_decode(self):
        panel=dict(evidence="MEASURED-PHYS",rom_zhash=PINS["v6-value-exact-pair"],
                   hz=46875000,clocks={k:dict(bytes=p.V8,rows=n,idle=1000*n,
                                               active=1000*n+20,work_delta=20)
                                        for k,n in (("x",1),("p",2))})
        pair=p.with_value_pair(fixture(),panel,"scheduled")["prompt_value"]
        one=p.with_decode_value(fixture(),panel,"scheduled")["decode_value"]
        self.assertEqual(one["clock"],pair["single"])
        self.assertEqual(pair["pair"]["rows"],2)
        p.check_value_layout(pair,one)
        for bad in (dict(one,mode="native"),dict(one,rom=PINS["v6-value-block"])):
            with self.assertRaises(ValueError):
                p.check_value_layout(pair,bad)

    def test_hint_moves_one_exact_fragment_without_moving_q0(self):
        for layer,kind,n in ((1,"v",52224),(2,"u",25600),(4,"q",28416),(6,"q",28416)):
            mark=p.landing_part(layer,p.mapping(),kind)
            self.assertEqual(n,mark[-1])
            for slots in (1,2,3,4):
                for lift in (False,True):
                    base=calendar(layer,slots=slots,lift=lift,long_first=True)
                    trial=calendar(layer,slots=slots,lift=lift,long_first=True,landing=mark)
                    self.assertEqual(base["stats"]["pi_reads"]-1,trial["stats"]["pi_reads"])
                    self.assertEqual(trial["stats"]["landed_bytes"],n)
                    self.assertEqual(base["stats"]["pi_bytes"]-n,trial["stats"]["pi_bytes"])
                    self.assertEqual(trial["stats"]["attn8_calls"],4)
                    self.assertEqual(trial["stats"]["attn4_calls"],28)
                    self.assertEqual(trial["count"],sum(trial["wall"].values()))
                    if kind=="u":
                        rows=[(b,label) for _,b,_,label in trial["spans"] if " V0 " in label]
                        self.assertTrue(any("26624 B join" in name for t,name in rows))
                        self.assertFalse(any("25600 B" in name for _,name in rows))
                        self.assertIn("reserved landing",rows[-1][1])
        with self.assertRaises(ValueError):
            p.landing_part(2,p.mapping(),"v")
        with self.assertRaises(ValueError):
            calendar(3,landing=mark)
        with self.assertRaises(ValueError):
            calendar(6,n=2,landing=mark)

    def test_decode_keeps_common_clock_and_replaces_one_vector_per_band(self):
        cal=fixture()
        v=dict(idle=120000,active=120018,work_delta=18,bytes=p.V8,rows=1)
        obs=dict(evidence="MEASURED-PHYS",rom_zhash=PINS["v6-value-ordered"],hz=46875000,clocks=dict(c=v))
        adjusted=p.with_decode_value(cal,obs)
        self.assertEqual(adjusted["clocks"],cal["clocks"])
        host=dict(norm=15,rope_and_kv=7,router=33,residual_norm=20)
        def run(n):
            return p.projection(adjusted,3,lambda size:(4,size//8,9),n,1,[7,6,4],host,emit=True)
        r=run(1)
        self.assertEqual(r["wall"]["attn8"],4*120000+18*r["stats"].get("v_paired",0))
        with self.assertRaises(ValueError):
            run(2)
        with self.assertRaises(ValueError):
            p.with_decode_value(fixture("a12"),obs)

    def test_prefill_pair_dispatch_and_odd_tail(self):
        v=dict(idle=8090,active=8108,work_delta=18,bytes=p.V8,rows=1)
        obs=dict(evidence="MEASURED-PHYS",rom_zhash=PINS["v6-value-multi"],hz=46875000,
                 clocks=dict(t=v,m=dict(v,rows=2,idle=13000,active=13018)))
        cal=p.with_value_pair(fixture(),obs)
        host=dict(norm=15,rope_and_kv=7,router=33,residual_norm=20)
        for n in (1,2,3,32,43):
            run=p.projection(cal,3,lambda size:(4,size//8,9),n,1,[7,6,4],host,emit=True)
            stats=run["stats"]
            self.assertEqual(stats["pi_bytes"],p.LAYER)
            self.assertEqual(stats["attn8_calls"],4*n)
            self.assertEqual(stats["v_pairs"],4*(n//2))
            self.assertEqual(stats["v_singles"],4*(n%2))
            self.assertEqual(run["wall"]["v_scatter"],4*n*240)
            self.assertEqual(run["wall"]["attn8"],4*((n//2)*13000+(n%2)*8090)+18*stats["v_paired"])
            self.assertEqual(run["count"],sum(run["wall"].values()))
        self.assertEqual(p.color_pages(43)["bytes"],188416)
        with self.assertRaises(ValueError):
            p.with_value_pair(fixture("a12"),obs)

    def test_one_layout_for_both_phases(self):
        def clock(cost,n):
            return dict(idle=cost,active=cost+18,work_delta=18,bytes=p.V8,rows=n)
        common=dict(evidence="MEASURED-PHYS",hz=46875000)
        pf=dict(common,rom_zhash=PINS["v6-value-prompt"],
                clocks=dict(t=clock(8000,1),b=clock(7400,1),m=clock(13000,2),s=clock(12000,2)))
        dc=dict(common,rom_zhash=PINS["v6-value-block"],clocks=dict(c=clock(8200,1),b=clock(7300,1)))
        host=dict(norm=15,rope_and_kv=7,router=33,residual_norm=20)
        def run(cal,n):
            return p.projection(cal,3,lambda size:(4,size//8,9),n,1,[7,6,4],host,emit=True)
        for mode,one,two,decode in (("native",8000,13000,8200),("stripe32",7400,12000,7300)):
            prompt=p.with_value_pair(fixture(),pf,mode)
            single=p.with_decode_value(fixture(),dc,mode)
            p.check_value_layout(prompt["prompt_value"],single["decode_value"])
            for n in (1,2,3,32,43):
                r=run(prompt,n)
                self.assertEqual(r["wall"]["attn8"],4*((n//2)*two+(n%2)*one)+18*r["stats"]["v_paired"])
                self.assertEqual(r["wall"]["v_scatter"],n*4*240)
                self.assertEqual(r["stats"]["pi_bytes"],p.LAYER)
            r=run(single,1)
            self.assertEqual(r["wall"]["attn8"],4*decode+18*r["stats"]["v_paired"])
            with self.assertRaises(ValueError):
                p.check_value_layout(prompt["prompt_value"],None)
            with self.assertRaises(ValueError):
                p.check_value_layout(prompt["prompt_value"],dict(single["decode_value"],mode="c"))
        with self.assertRaises(ValueError):
            p.with_value_pair(fixture(),dc,"stripe32")
        with self.assertRaises(ValueError):
            p.with_decode_value(fixture(),pf,"native")
        with self.assertRaises(ValueError):
            p.check_value_layout(p.with_value_pair(fixture(),pf,"native")["prompt_value"],single["decode_value"])
        p.check_value_layout(dict(mode="m"),dict(mode="c"))

    def test_physical_owners_and_pages(self):
        plan=p.plan()
        self.assertEqual(plan["starts"][0],0x1900000)
        self.assertEqual(plan["requests"],dict(q=172,k=60,v=68,o=172))
        self.assertEqual(p.parts(0)[14][2],((0x2500000,p.Q4),))
        intervals=[]
        for layer in range(12):
            for role,b,parts in p.parts(layer):
                size=p.V8 if role=="v" else p.Q4
                self.assertEqual(sum(k for _,k in parts),size)
                self.assertEqual(parts[0][0]+size,parts[-1][0]+parts[-1][1])
                for a,k in parts:
                    self.assertLessEqual(k,65536)
                    self.assertEqual(a//p.PAGE,(a+k-1)//p.PAGE)
                    self.assertGreaterEqual(a,p.RETAIN_END)
                    self.assertTrue(a+k<=p.PROGRAM[0] or a>=p.AFTER_PROGRAM)
                    self.assertLessEqual(a+k,p.END)
                    intervals.append((a,a+k))
        intervals.sort()
        self.assertTrue(all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:])))
        self.assertEqual(sum(hi-lo for lo,hi in plan["extents"]),12054528)
        bad=list(p.mapping())
        bad[-1]+=4096
        with self.assertRaises(ValueError):
            p.plan(tuple(bad))

    def test_single_active_read_and_tiled_join(self):
        for slots in range(1,5):
            for ordered in (False,True):
                for lift in (False,True):
                    v=calendar(layer=2,n=4,l=1,slots=slots,lift=lift,long_first=ordered)
                    self.assertEqual(v["count"],sum(v["wall"].values()))
                    s=v["stats"]
                    self.assertEqual(s["pi_bytes"],p.LAYER-lift*p.Q4)
                    self.assertEqual(s["attn4_calls"],40)
                    self.assertEqual(s["attn8_calls"],16)
                    self.assertEqual(s["pi_wire"],v["wall"]["pi_exposed"]+s["pi_hidden"])
                    for who in ("cpu","rsp","pi"):
                        busy=sorted((a,b) for a,b,resources,_ in v["spans"] if who in resources)
                        self.assertTrue(all(a[1]<=b[0] for a,b in zip(busy,busy[1:])))
                    if slots==1:
                        # Host normalization and reader work may overlap a
                        # first fill. The single slot cannot carry a consumer.
                        self.assertEqual(s["paired_body_delta"],0)
                        self.assertEqual(s["partial_body_overlap"],0)
                    self.assertEqual(v["wall"]["attn8"],16*8090+s["v_paired"]*18)
                    self.assertLessEqual(s["v_paired"],3)

    def test_last_query_still_appends_every_kv(self):
        a=calendar(layer=11,n=32,l=0,impl="a12")
        self.assertEqual(a["stats"]["pi_bytes"],4*(p.Q4+p.V8))
        self.assertEqual(a["wall"]["rope_and_kv"],7*32)
        self.assertEqual(a["wall"]["body_prepare"],(19+20)*32)
        self.assertEqual(a["wall"]["body_setup"],6+7)
        self.assertEqual(a["wall"]["router"],0)
        self.assertEqual(a["wall"]["av"],0)
        with self.assertRaises(ValueError):
            calendar(l=0,lift=True)

    def test_input_preparation_is_per_vector_and_switch_per_phase(self):
        for impl in ("rsp","a12","t"):
            a=calendar(layer=10,n=21,l=21,impl=impl)
            r=impl!="t"
            self.assertEqual(a["wall"]["body_prepare"],21*(40+r*19))
            self.assertEqual(a["wall"]["body_setup"],6+r*13)
            self.assertEqual(a["stats"]["attn8_calls"],21*4)
            self.assertEqual(a["stats"]["attn4_calls"],21*28)
            self.assertEqual(a["stats"]["pi_bytes"],p.LAYER)
            self.assertIn("K1", " ".join(i[3] for i in a["spans"]))
            self.assertEqual(sum("rsp" in resources and " V" in label
                                for _,_,resources,label in a["spans"]),r*84)
        serial=calendar(block_wire=True)
        self.assertEqual(serial["stats"]["paired_body_delta"],0)
        self.assertEqual(serial["stats"]["pi_hidden"],0)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
