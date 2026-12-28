"""Control leakage, byte ownership and calibrated clocks for early prefetch."""
from itertools import pairwise
import unittest

from . import v6_early_slates as e


class Slates(unittest.TestCase):
    def test_probe_preserves_the_forecast_schedule(self):
        self.assertEqual(e.configuration("fixed"), ("fixed",""))
        self.assertEqual(e.configuration("probe4only611+b106"), ("probe4only611","b106"))
        self.assertEqual(e.configuration("ringvalue611+b106"), ("ringvalue611","b106"))
        self.assertEqual(e.configuration("refit611+row32c"), ("refit611","row32c"))
        self.assertEqual(e.CHECKPOINTS["row32"], ("nominal",None))
        self.assertEqual(e.CHECKPOINTS["b106"], ("nominal",106))
        for bad in ("fixed+row32", "refit611+", "fit611+b106+row32", "none"):
            with self.assertRaises(ValueError):
                e.configuration(bad)

    def test_landing_uses_joint_clock_and_no_hint_for_layer_zero(self):
        from scripts.test_v6_hint_landing import TARGET,receipt,runner
        from .v6_stream_price import hint_landing
        panel=hint_landing(runner.logs.verify(TARGET,receipt()))
        config=dict(placement=e.projection.plan())
        self.assertIsNone(e.landing_hint(panel,config,0,"v"))
        self.assertIsNone(e.landing_hint(panel,config,1,"u"))
        for i,kind,name in ((1,"v","v"),(2,"v","u"),(1,"q","q"),(2,"u","u")):
            fragment,price,parts=e.landing_hint(panel,config,i,kind)
            self.assertEqual(fragment[-1],panel["clocks"][name]["bytes"])
            self.assertEqual(price,panel["clocks"][name]["wall"])
            self.assertEqual(price,sum(n for n,_,_ in parts))
        panel["clocks"]["u"]["wall"]+=1
        with self.assertRaises(ValueError):
            e.landing_hint(panel,config,2,"v")

    def test_prep_is_paid_once_per_input_and_image_change(self):
        gate=dict(act=100,setup=9)
        down=dict(act=66,setup=19)
        signed=dict(act=81,setup=12)
        setup=dict(stream_panel=dict(details=dict(gate4=dict(prep=gate),dn4=dict(prep=down))),
                   signed_panel=dict(details={"dn6/signed":dict(prep=signed)}))
        rates=dict(gate4_act=100,gup4_act=777,gate4_setup=9,dn4_act=66,dn6_act=81,dn6_setup=12,combine=15)
        port=dict(active=70,to_len=20,lead=29,join=31)
        setup["activation_panel"]=dict(clocks={dn:dict(serial=price,bytes=n,carry=port,cautious=port)
                                                for dn,price,n in (("dn4",66,18944),("dn6",81,26880))})
        for policy in e.PREP_CASES:
            get,early=e.prep_plan(setup,policy)
            self.assertEqual(e.release_for(policy),"stage611")
            self.assertEqual(early,100 if policy=="eager611" else 0)
            for down,activation,code in ((288,364,9),(420,424,84)):
                plan=get(down)
                if policy in e.ISOLATE:
                    self.assertEqual(plan.activation_carry is not None,down==e.ISOLATE[policy])
                self.assertEqual(plan.normalized+early+4*plan.down_activation,activation)
                self.assertEqual(plan.q6_setup,12 if down==420 else None)
                i=e.DOWNS.index(down)
                position="x",1,3,45,[(1,2,3,4)]*12
                parts=dict.fromkeys(e.p.TERMS,0)
                if plan.activation_carry:
                    self.assertEqual(plan.activation_carry.gate_check,policy!="carry611")
                    parts["activation_prep_delta"]=port["active"]-plan.down_activation
                    activation+=parts["activation_prep_delta"]
                embedded=activation+code-early
                parts.update(host_gap=embedded+32)
                row=dict(id="x",step=1,layer=i,keys=[1,2,3,4],components=parts,expert_count=embedded+35,
                         controller_count=3,early_activation=early,embedded_prep=embedded)
                terms=e.joined.layer_price(row,i,position,rates)
                self.assertEqual(terms["expert_host_gap"],32)
                self.assertEqual(terms["activation"]+early,activation)
                self.assertEqual(terms["code"],code)
                self.assertEqual(sum(terms.values())+early,activation+code+50)
                with self.assertRaises(ValueError):
                    e.joined.layer_price(dict(row,embedded_prep=embedded+1),i,position,rates)

    def test_matched_request_losses_include_full_credit(self):
        from .v6_early_score import contrast
        before=[dict(id=str(i),prompt=3,generated=5,steps=4,reason="eos",turn_ms=200) for i in range(3)]
        after=[dict(t,turn_ms=201-i) for i,t in enumerate(before)]
        grades={t["id"]:dict(t,grades=dict(data="F",engram="P")) for t in before}
        paired=contrast(before,after[::-1],grades)
        self.assertEqual(paired["slower_ids"],["0"])
        self.assertEqual(paired["summary"]["data_full_slower"],1)
        self.assertEqual(paired["summary"]["engram_full_slower"],0)
        self.assertEqual(paired["summary"]["tied"],1)
        self.assertEqual(paired["summary"]["faster"],1)
        after[2]["steps"]+=1
        with self.assertRaises(ValueError):
            contrast(before,after,grades)

    def test_early_head_poll_cannot_also_be_blocked(self):
        from . import v6_resource_trace as tr
        from .v6_live_attention import observed
        for visible in (1175,1176,3350,3521,8044):
            spans,waits=[],[]
            end,loss=observed(1000,visible,350,2344,0)
            stop=tr.early_gate(1,1000,visible-90,visible,8,350,2344,loss,spans,waits)
            self.assertEqual(stop,end)
            self.assertEqual(tr.validate(dict(spans=spans,waits=waits,ticks=end)),["cpu"])
            self.assertEqual(sum(b-a for a,b,_,_ in spans)+sum(w["end"]-w["start"] for w in waits),end-1000)
            self.assertTrue(all(w["release"]==end for w in waits))
            if visible==3350:
                self.assertEqual([w["cause"] for w in waits],
                                  ["SD transfer pending","HEAD visibility delay","Next legal HEAD poll"])

    def test_short_list_only_moves_the_forecast_tail(self):
        valid={(1,k):(0x3000000+0x20000*k,) for k in range(4)}
        owners,jobs,_,slate=e.wide_issue(1,0,valid,{},range(8),front=True,align=True,
                                          edges=e.staging_edges("stage611"))
        before=[tuple(j) for j in jobs]
        self.assertEqual(e.trim_tails(1,range(8),slate,jobs,58366),())
        self.assertEqual(e.trim_tails(1,range(8),slate,jobs,58367),(3,))
        self.assertEqual([tuple(j) for j in jobs[:-1]],before[:-1])
        src,n,addr=before[-1]
        self.assertEqual(jobs[-1],[src,n-56,addr])
        pack=e.p.v6c
        # A different actual order neither moves address owners nor trims the
        # actual rank-four prefix by mistake. A miss has no cold compensation.
        order=tuple(tuple(owners[i]) for i in (3,0,2,1))
        cut=pack.bind_staging(order,"stage611",(0,))
        self.assertEqual(cut.ends,(555,611,611,611))
        self.assertEqual(pack.bind_staging(order,"stage611").ends,(611,)*4)
        for line in (288,420):
            for i,start in enumerate(cut.ends):
                edges,_=pack.demand_edges(line,111,4,i,cut)
                self.assertEqual(edges[:2],(start,636))
                reads=pack.rank_plan(line,111,order[i],rank=i,release=cut)
                self.assertEqual(sum(head==0 for head,_ in reads),10 if i==0 else 11)
                self.assertEqual(sum(n for _,pieces in reads for _,n,_,_ in pieces),
                                 pack.offsets(line)[-1])
        with self.assertRaises(ValueError):
            pack.bind_staging(((),*order[1:]),"stage611",(0,))
        with self.assertRaises(ValueError):
            pack.bind_staging(order,"finish12",(0,))
        for gap,round_up,target in ((0,True,()),(120000,False,(3,2)),
                                    (120000,True,(3,2,1)),(300000,True,(3,2,1,0))):
            jobs=list(before)
            keys=e.trim_tails(1,range(8),slate,jobs,gap,4,round_up)
            self.assertEqual(keys,target)
            bound=pack.bind_staging(tuple(map(tuple,owners[:4])),"stage611",keys)
            for i,stop in enumerate(bound.ends):
                self.assertEqual(stop,111+jobs[2*i][1]+jobs[2*i+1][1])

    def test_handoff_requires_failed_head_and_preserves_sample_phase(self):
        from . import v6_resource_trace as tr
        poll,idle,act=350,2344,29357
        first=1000
        period=poll+idle
        for gap in (1,12*period,12*period+1,45*period):
            ready=first+poll//2+gap
            end,loss=e.joined.observe_list(first,ready,poll,idle,0,act,12)
            self.assertEqual(end,first+max(12,(gap+period-1)//period)*period+poll)
            self.assertEqual(loss,end-first-poll-act)
            spans,waits=[],[]
            stop=tr.early_gate(2,first,ready-200,ready,12,poll,idle,loss,spans,waits,prep=act,skip=12)
            self.assertEqual(stop,end)
            self.assertEqual(spans[1][:3],[first+poll,first+poll+act,["prep"]])
            self.assertEqual(spans[2][0],first+12*period)
            self.assertEqual(sum(b-a for a,b,_,_ in spans)+sum(w["end"]-w["start"] for w in waits),end-first)
            self.assertTrue(all(w["release"]==end for w in waits))
            tr.validate(dict(spans=spans,waits=waits,ticks=end))
        self.assertEqual(e.joined.observe_list(first,first+poll//2,poll,idle,0,act,12),
                         (first+poll+act,0))
        with self.assertRaises(ValueError):
            e.joined.observe_list(first,first+50000,poll,idle,0,act,11)

    def test_staged_suffix_does_not_extend_retained_four(self):
        pack=e.p.v6c
        for case,counts,last,ready in (("stage555",[222,222],555,10),("stage611",[256,244],611,11)):
            edges=e.staging_edges(case)
            valid={(1,k):(0x3000000+0x20000*k,) for k in range(4)}
            hot,jobs,admit,pages=e.wide_issue(1,0,valid,{},range(8),front=True,align=True,edges=edges)
            self.assertEqual([j[1] for j in jobs],counts*4)
            self.assertEqual(len(pages),12)
            self.assertFalse(admit)
            stable=tuple(0x100000+s*512 for s in e.WARM[:-1])
            owners=(stable,tuple(hot[1]),(),tuple(hot[3]))
            bound=pack.bind_staging(owners,case)
            self.assertEqual(bound.ends,(558,last,0,last))
            for down in (288,420):
                _,pubs=pack.release_plan(down,111,tuple(map(len,owners)),release=bound)
                for rank,owner in enumerate(owners):
                    plan=pack.rank_plan(down,111,owner,rank=rank,release=bound)
                    limits=pack.demand_edges(down,111,len(owner),rank,bound)[0]
                    self.assertEqual(limits[0],bound.ends[rank])
                    self.assertEqual(sum(n==0 for n,_ in plan),[10,ready,0,ready][rank])
                    claims=[c for p in pubs if p.rank==rank for c in p.claims]
                    self.assertEqual([(c.offset,c.size) for c in claims],
                                     [(a*512,(b-a)*512) for a,b in pairwise(limits)])
                    pos=0
                    for need,parts in plan:
                        for addr,n,dst,src in parts:
                            self.assertEqual(src,pos)
                            self.assertEqual(addr//131072,(addr+n-1)//131072)
                            if pos>=limits[0]*512:
                                self.assertEqual(addr,pack.SCRATCH+pos)
                                self.assertGreaterEqual(limits[need]*512,pos+n)
                            elif rank in (1,3) and pos>=111*512:
                                start=jobs[rank*2][2]
                                self.assertEqual(addr,start+pos-111*512)
                                self.assertLessEqual(pos+n,limits[0]*512)
                            pos+=n
                    self.assertEqual(pos,pack.offsets(down)[-1])

    def test_physical_first_cold_job_closes_only_complete_bands(self):
        pack=e.p.v6c
        valid={(1,k):(0x3000000+0x20000*k,) for k in range(4)}
        hot,_,_,_=e.wide_issue(1,0,valid,{},range(8),front=True,align=True,
                               edges=e.staging_edges("stage611"))
        owners=tuple(tuple(hot[k]) for k in range(4))
        old=pack.bind_staging(owners,"stage611")
        for case,stop,done in (("finish12",666,12),("finish13",722,13)):
            new=pack.bind_staging(owners,case)
            for down in (288,420):
                _,pub=pack.release_plan(down,111,(4,4,4,4),release=new)
                for rank,owner in enumerate(owners):
                    before=pack.rank_plan(down,111,owner,rank=rank,release=old)
                    after=pack.rank_plan(down,111,owner,rank=rank,release=new)
                    edges=pack.demand_edges(down,111,4,rank,new)[0]
                    self.assertEqual(edges[:2],(611,stop))
                    self.assertEqual(edges[2:],pack.demand_edges(down,111,4,rank,old)[0][2:])
                    self.assertEqual([ps for _,ps in before],[ps for _,ps in after])
                    self.assertEqual([n for n,_ in after[:done]],[0]*11+[1]*(done-11))
                    self.assertEqual(before[done:],after[done:])
                    self.assertGreater(after[done][0],1)
                    self.assertEqual([(x.offset,x.size) for p in pub if p.rank==rank for x in p.claims],
                                     [(a*512,(b-a)*512) for a,b in pairwise(edges)])
                    for (need,_),end in zip(after,pack.offsets(down)[1:],strict=True):
                        self.assertLessEqual(end,edges[need]*512)

    def test_stage_boundaries_follow_middle_calls_in_wall_order(self):
        key="v6-router-hint"
        c=[dict(fixture="regular",act=x,setup=3,work=9,drain=5,rank_count=7,wall=x+24)
           for x in (200,40,20,1)]
        price=dict(evidence="MEASURED-PHYS",target=key,hz=46875000,rom_zhash=e.joined.PINS[key],
                   clocks=dict(regular=dict(wall=54)),cases=c)
        parts=e.hint_parts(price,54)
        self.assertEqual([p[:2] for p in parts],[(30,"cpu"),(3,"consumer"),(9,"consumer"),
                                                  (5,"consumer"),(7,"cpu")])
        c[1]["work"]+=1
        with self.assertRaises(ValueError):
            e.hint_parts(price,54)

    def test_band_aligned_slate_and_full_head_merge(self):
        # Resident depth 1. On each two-page extension only the true
        # warm-to-cold transition remains split in the first 11 bands.
        fixed={(1,k):(0x3000000+0x20000*k,) for k in range(4)}
        ref=e.wide_issue(1,60,dict(fixed),{},range(8),front=True)
        hot,jobs,admit,slate=e.wide_issue(1,60,dict(fixed),{},range(8),front=True,align=True)
        self.assertEqual([n for _,n,_ in jobs],[222,225]*4)
        self.assertEqual((admit,slate),ref[2:])
        self.assertEqual([s+i for s,n,_ in jobs for i in range(n)],
                         [s+i for s,n,_ in ref[1] for i in range(n)])
        for down in (288,420):
            for k in range(4):
                plans=[e.p.v6c.rank_plan(down,111,hot[k],rank=k,release=rel)
                       for rel in ("taper888","taper888-fused")]
                self.assertEqual([len(v) for h,v in plans[1][:11]],[1]*10+[2])
                self.assertEqual([h for h,v in plans[0]],[h for h,v in plans[1]])
                for (_,orig),(_,fused) in zip(*plans,strict=True):
                    # Compare expanded source, destination, and logical
                    # positions for every sector-sized subpiece and tail.
                    def expand(parts):
                        return [(a+i,d+i,s+i) for a,n,d,s in parts for i in range(0,n,256)]
                    self.assertEqual(expand(orig),expand(fused))
                    self.assertTrue(all(a//131072==(a+n-1)//131072 and n<=65536 for a,n,_,_ in fused))

    def test_real_call_replaces_the_normalization_once(self):
        t="v6-router-layout"
        obs=dict(target=t,rom_zhash=e.joined.PINS[t],hz=46875000,evidence="MEASURED-PHYS",
                 clocks={"regular":{"p":{"wall":244165.5,"scores":200000,"prob":800}}})
        clock=e.projection.with_router({},obs)
        before=dict(norm=10079,residual_norm=17579,router=112500)
        after=e.projection.route_host(clock,before)
        self.assertEqual(after,dict(norm=10079,residual_norm=7500,router=244166))
        self.assertEqual(before["router"],112500)
        with self.assertRaises(ValueError):
            e.projection.with_router({},obs,"e")

    def test_no_duplicate_missing_prefixes(self):
        warm=[1,2,3,4]+[0]*20
        order=list(range(24))
        old=[(k,q) for q in range(4) for k in order]
        self.assertEqual(e.policy_order("short2",order,warm,old),[(0,1),(1,2)])
        for policy in ("fixed","one","two","round","front"):
            jobs=e.policy_order(policy,order,warm,old)
            self.assertEqual(len(jobs),8)
            depths=warm[:]
            for k,q in jobs:
                self.assertEqual(q,depths[k])
                depths[k]+=1
        with self.assertRaises(ValueError):
            e.policy_order("front",[1]*8,warm,old)

    def test_grouped_jobs_reconstruct_logical_reads(self):
        """Track every early sector back to its exact source and byte owner."""
        order=list(range(24))
        for front,align in ((False,False),(True,False),(True,True)):
            for initial in ([0]*8,[1]*8,[1,0,4,2,1,0,2,3],[4,4,4,3,2,0,1,0]):
                for layer in (0,1):
                    valid={(layer,k):tuple(0x100000+0x80000*k+s*512 for s in e.WARM[:depth])
                           for k,depth in enumerate(initial) if depth}
                    lazy={(layer,k):0x2f00000+0x20000*k for k in (1,3,5)}
                    before=dict(valid)
                    owners,jobs,admit,pages=e.wide_issue(layer,62,valid,lazy,order,front=front,align=align)
                    self.assertLessEqual(len(jobs),8)
                    self.assertEqual(sum(n for _,n,_ in jobs),sum(e.WARM[q+1]-e.WARM[q] for _,q in pages))
                    writes={}
                    for src,n,addr in jobs:
                        self.assertLessEqual(n,256)
                        self.assertEqual(addr//131072,(addr+512*n-1)//131072)
                        for s in range(n):
                            dest=addr+512*s
                            self.assertNotIn(dest,writes)
                            writes[dest]=src+s
                    for k,page in pages:
                        off=owners[k][page]
                        for s in range(e.WARM[page],e.WARM[page+1]):
                            self.assertEqual(writes.pop(off+(s-e.WARM[page])*512),
                                             e.SOURCES[layer]["bases_by_key"][k]+s)
                    self.assertFalse(writes)
                    self.assertEqual(len(valid),len(before)+len(admit))
                    for h in admit:
                        self.assertEqual(h["full_head"],62+len(jobs))
                        self.assertEqual(valid[layer,h["key"]],(lazy[layer,h["key"]],))
                    for rank,hot in enumerate(owners[:4]):
                        for need,parts in e.p.v6c.rank_plan(e.DOWNS[layer],111,hot,rank=rank,release=e.RELEASE):
                            self.assertTrue(all(a//131072==(a+n-1)//131072 and n<=65536 for a,n,_,_ in parts))
                            self.assertTrue(all(x[3]+x[1]==y[3] for x,y in pairwise(parts)))

    def test_wide_capacity_and_servicing(self):
        fixed={(1,k):(0x3000000+0x20000*k,) for k in range(4)}
        o,j,a,s=e.wide_issue(1,0,fixed,{},range(8))
        self.assertEqual([len(v) for v in o[:4]],[4]*4)
        self.assertEqual(len(s),12)
        self.assertEqual([n for _,n,_ in j],[256,191]*4)
        endpoints=list(range(300000,2400001,300000))
        self.assertEqual(e.joined.raw_service(endpoints,j[:2]),e.joined.raw_service(endpoints,j)[:2])
        with self.assertRaises(ValueError):
            e.joined.raw_service(endpoints,j+j[:1])


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.74
