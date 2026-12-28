"""Synthetic calendar checks. No guest, physical trace or external files."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from . import ledger_score
from .advance import equal_work, edges
from .rank_order import table_order, boundary, compare, ranges
from .prefetch import owner, quiet, source_spans, early_slots, landing
from .landing_frame import reserve
from .landing_frame_score import claims
from .. import v6_projection as projection
from .frame import Window
from .projection_control import deferred, demand
from .staging_carry import split_boundaries, interaction
from .staged import legacy, pack
from .coalesce import merge, startup, tariff
from .budget_frame_score import short_boundary
from .state_edges import terminal, explain
from .return_retry import CRC, fault_at
from .return_probe import branch
from .strips import Strips
from .strips_score import verify_pages
from .signed_handoff import homes
from .signed_handoff_score import probes,pin_edges
from .read_feedback import Feed
from ..v6_pi_lookahead import Policy,simulate
from ..test_v6_search_adapter import model

from ..v6_packed_experts import v6c_transfers
from .ledger import Layer, bind, ticks, run_layer, carry_brackets

def tiny():
    owners = ((),)*4
    placement, plan = v6c_transfers(288, owners)
    posts, jobs, reads, polls, groups = [], [], [], [], []
    now = 0
    base = 59
    ack = [0]*4
    # A deliberately serial calendar. Each next group is posted as soon
    # as the previous rank returns, followed by one two-sample idle loop.
    for i, rel in enumerate(placement.releases):
        r = rel.rank
        start = len(jobs)
        posts.append(dict(tail_before=base+start, tail_after=base+start+rel.jobs,
                          head=base+start, issue=now, published=now+1300,
                          release=dict(head=rel.head, fence=[list(f) for f in rel.fence])))
        now += 1300
        for claim in rel.claims:
            n = claim.size//512
            jobs.append(dict(rank=r, cart=claim.address, sectors=n, published=now,
                             file_sector=4096*r+claim.offset//512, head=base+len(jobs)+1,
                             service=[now, now+12000+1000*n]))
        seen = len(jobs)
        groups.append(dict(need=seen, first_read=len(polls), stop_read=len(polls)+2))
        now += 800000
        polls.extend([dict(start=now, end=now+156, head=base+start),
                      dict(start=now+3142, end=now+3298, head=base+seen)])
        now += 3300
        if i and rel.first == 0:
            continue
        for band in range(28*r, 28*(r+1)):
            need, pieces = plan.rows[band]
            for part, (cart, size, dest, off) in enumerate(pieces):
                ack[r] += size
                reads.append(dict(rank=r, band=band, part=part, cart=cart, size=size, dest=dest,
                                  file_byte_offset=4096*r*512+off, issue=now, joined=now+size,
                                  cart_owner="scratch", required_head=base+need, wire=None,
                                  head=base+seen, ack=ack[r]))
                now += size+10
    return dict(depths=[0]*4, first_demand=base, prefix_owners=owners, demand_jobs=jobs,
                publications=posts, events=[], head_reads=polls, pi=reads,
                wait_groups=groups, count=now)


class LedgerTests(unittest.TestCase):
    def test_external_head_replay(self):
        args=model().services["resident1"],(0,)*4,Policy()
        reference=simulate(*args,detail=True)
        def identity(reason,ready,sent):
            return None
        self.assertEqual(simulate(*args,detail=True,read_head=identity),reference)
        for bad in (lambda _,r,s:s+1,lambda _,r,s:r-1,lambda _,r,s:True):
            with self.assertRaisesRegex(ValueError,"outside published"):
                simulate(*args,detail=True,read_head=bad)
        with self.assertRaisesRegex(ValueError,"individual"):
            simulate(*args,read_head=identity)
        with self.assertRaisesRegex(ValueError,"individual"):
            simulate(*args,detail=True,fast_idle=True,read_head=identity)
        feed=Feed([("idle",6,2)],resume=True)
        with self.assertRaisesRegex(ValueError,"path changed"):
            feed("idle",0,7)
        self.assertEqual(feed("idle",0,6),2)
        self.assertIsNone(feed("idle",2,6))
        feed.complete()
        with self.assertRaisesRegex(ValueError,"missing"):
            Feed([])("idle",2,6)

    def test_fill_never_seeded_over_scratch(self):
        base=0x2600000
        s=Strips({"start":1590},(),((base,432,100),),((0x100000,65520),),10)
        piece=(base+256,28416,432*512+256)
        hot=(0x2900000,512,88)
        self.assertEqual(homes(s,[],[piece,hot]),([],[hot]))
        for c,h in (([piece],[]),([],[(base+256,28416,432*512)]),
                    ([],[(base-256,512,432*512-256)]),([],[(*s.reads[0],42)]),
                    ([],[(0x3f00000,512,0)])):
            with self.assertRaises(ValueError):
                homes(s,c,h)

    def test_row_elapsed_and_high_ack(self):
        hi=dict(issue=10,joined=40,wire=[12,27],issue_span=[10,14],join_span=[34,40],
                finish=27,probe=[30,34],probe_idle=True,part=1,overlap="high",rank=0,
                file_byte_offset=600,size=80,ack=100,band=23)
        lo=dict(rank=0,file_byte_offset=500,size=100,ack=280,overlap="row_low")
        before,after=carry_brackets(hi,{},set())
        self.assertEqual((before,after),(ticks(12)-ticks(10),ticks(40)-ticks(34)))
        a=dict(index=0,rank=0,source=600,cart=2000,size=80,offset=200,ack=100,
               issue=500,launch=500+before,end=540,joined=500+ticks(40)-ticks(10))
        b=dict(index=1,rank=0,source=500,cart=1900,size=100,offset=100,ack=280,
               issue=a["joined"])
        native=dict(pi=[hi,lo])
        row,=probes(dict(pi=[a,b]),native)
        self.assertEqual(row["margin"],ticks(30)-ticks(10)-40)
        for bad in ([dict(a,end=row["start"]+1),b],[a,dict(b,issue=b["issue"]+1)],
                    [dict(a,ack=200),b]):
            with self.assertRaises(ValueError):
                probes(dict(pi=bad),native)
        with self.assertRaises(ValueError):
            carry_brackets(dict(hi,probe_idle=False),{},set())

    def test_unrecorded_edges(self):
        job=dict(rx=10,ack=40,head=55,visible=70,commit=49)
        pins=[dict(tick=t,before=a,value=b) for t,a,b in
              ((1,0,2),(3,2,3),(42,3,2),(44,2,0))]
        pin_edges(dict(sd=[job],pins=pins))
        self.assertEqual((job["idle"],job["late_commit"]),(44,1))
        with self.assertRaises(ValueError):
            pin_edges(dict(sd=[dict(job,head=49)],pins=pins))
        with self.assertRaises(ValueError):
            pin_edges(dict(sd=[job],pins=[*pins[:-1],dict(pins[-1],tick=45)]))

    def test_verified_split_follows_full_status(self):
        cart=0x2839000
        s=Strips(dict(cursor=64),(),((cart,512,100),),(),0)
        end=dict(elapsed=99)
        final=dict(readback=56832,pieces=2,seams=1,floor=3,slot=0,stops=1)
        rows=[dict(index=0,offset=0,cart=cart,length=28672,start=101,end=201,floor=3),
              dict(index=0,offset=28672,cart=cart+28672,length=28160,start=201,end=301,floor=4)]
        verify_pages(s,rows,end,final)
        self.assertEqual(rows[1]["source"],512*512+28672)
        for bad in (dict(offset=28671),dict(cart=cart),dict(start=200),dict(floor=0)):
            with self.assertRaisesRegex(ValueError,"wrong verification"):
                verify_pages(s,[rows[0],dict(rows[1],**bad)],end,final)
        with self.assertRaisesRegex(ValueError,"changed ring"):
            verify_pages(s,rows,end,dict(final,slot=63))

    def test_recheck_replaces_only_gate_transition(self):
        native=dict(events=[dict(kind="gate",args=[0],end=150)],
                    pi=[dict(band=16,part=0,size=18944,required_head=52,
                             overlap="activation",issue=210)])
        a=(1,7,0,100,0,0,0,0,0,0,0)
        b=(3,1,348,260,12,17,45,0,0,0,0)
        layer=Layer(1,40,0,0,(),(),(),(a,b),((0,100),(448,708)))
        w=Window(layer,native,0,{3:dict(action=2)},0)
        changed,j,cost=branch(w,(10,25,80))
        self.assertEqual((j,cost,changed.gates[3]["action"]),(1,43,3))
        self.assertEqual(changed.layer.actions[1][0],1)
        self.assertEqual(changed.layer.actions[2][3:],b[3:])
        self.assertEqual(changed.layer.reference[j],(341,373))
        self.assertEqual(sum(q[2]+q[3] for q in changed.layer.actions),708+cost)
        with self.assertRaisesRegex(ValueError,"positive cost"):
            branch(w,(10,25,30))

    def test_fault_maps_by_file_sector(self):
        for cut in (555,611):
            descriptors=((0,cut-367,10367,0),(0,636-cut,10000+cut,0),(0,139,10636,0))
            layer=Layer(1,0,0,0,(),descriptors,(),(),())
            for sector in (554,555,610,611,635,636):
                j=0 if sector<cut else (1 if sector<636 else 2)
                self.assertEqual(fault_at(layer,10000,sector,CRC),
                                 (j,sector-(367,cut,636)[j],CRC))
            for missing_or_duplicate in (descriptors[:1],descriptors+descriptors[1:]):
                with self.assertRaisesRegex(ValueError,"unique issued"):
                    fault_at(replace(layer,descriptors=missing_or_duplicate),10000,635,CRC)

    def test_landed_suffix_billed_once(self):
        i=2
        _,_,a,n=projection.landing_part(i,projection.mapping(),"u")
        moved=[10,510,["pi_owner"],f"L2 V0 {n} B · 0x{a:x} · W8 issue through clear"]
        trace=dict(layers=[{},{},{"start":10}],spans=[moved,
            [10,14,["cpu"],"L2 W8 prefetch only · body PI length write"],
            [14,490,["cpu"],"L2 W8 prefetch only · rank"],
            [490,505,["cpu"],"L2 W8 prefetch only · PI status through idle"],
            [505,510,["cpu"],"L2 W8 prefetch only · PI clear and leave"],
            [510,550,["cpu"],"L2 list publication"]])
        fragments=tuple((b,k,0,b,4,0,0,1) for _,_,parts in projection.parts(i)
                        for b,k in parts if (b,k)!=(a,n))
        layer=Layer(i,40,0,0,(),(),fragments,
                    ((0,0,0,80,0,8,0,0,0,0,0),(3,0,0,60,0,1,3,0,0,0,0)),
                    ((0,80),(80,140)),early=8)
        window=Window(layer,{},90,{},ticks(510))
        full=reserve(window,0,trace)
        self.assertEqual((full.quiet,full.layer.actions[2][1]),(ticks(10),1))
        self.assertEqual(full.layer.fragments[0][:2],(a,25600))
        self.assertIn((a-26624,26624),[(f[0],f[1]) for f in full.layer.fragments])
        def observe(late):
            pi=[dict(rank=4,action=j,cart=b,source=b,size=k,ack=0,seen=0,need=0,
                     issue=2000,joined=2100) for j,(b,k,*_) in enumerate(full.layer.fragments)]
            end=ticks(500)+max(0,late)
            pi[0].update(issue=0,launch=ticks(4),end=ticks(480)+late,joined=end,minimum=2)
            data=dict(pi=pi,posts=[dict(start=end,end=end+80,action=1)],reads=[dict(start=2400)])
            result,=claims(data,full)
            return result
        self.assertEqual(observe(-30)["slack"],30)
        self.assertEqual(observe(4)["spill"],4)
        with self.assertRaisesRegex(ValueError,"duplicated"):
            reserve(replace(window,layer=full.layer),0,trace)
        moved[3]=moved[3].replace("25600","52224")
        with self.assertRaisesRegex(ValueError,"one exact"):
            landing(trace,i)

    def test_merged_flag_fall_and_timestamp_tie(self):
        job=dict(rx=100,ack=132,commit=164,head=350,visible=401,n=0,slot=0,sectors=111)
        self.assertEqual(terminal(job),(134,134,[(0,134)]))
        self.assertEqual(terminal(dict(job,ack=131)),(134,133,[(2,133),(0,134)]))
        self.assertEqual(terminal(dict(job,ack=133)),(134,135,[(1,134),(0,135)]))
        pins=[dict(tick=t,before=u,value=v) for t,u,v in ((4,0,2),(12,2,3),(134,3,0))]
        bus=[dict(sd=[job],end=dict(joins=0,jobs=1,stops=1),pins=pins)]
        words=[dict(ticks=t,kind=5,index=i,value=v)
               for i,(t,v) in enumerate(((1,2),(0,3),(4,0)))]
        r,=explain(bus,words,live=True)
        self.assertEqual((r["tie"],r["equal_ticks"],r["commit_lag"]),(1,1,30))
        job["ack"]+=1
        with self.assertRaisesRegex(ValueError,"level"):
            explain(bus,words,live=True)

    def test_returning_tail_needs_two_observed_heads(self):
        def job(start, size, seen=0):
            return dict(cart=pack.SCRATCH+512*start,lba=1000+start,sectors=size,
                        slot=start%64,visible=seen)
        def piece(i):
            offset=555*512+i*28416
            return dict(rank=0,offset=offset,size=28416,source=1000*512+offset,
                        cart=pack.SCRATCH+offset,need=3+i,seen=3+i,ack=offset+28416,
                        prefix=0,issue=10+i*8,joined=16+i*8)
        bus=dict(sd=[job(111,256),job(367,188),job(555,81,8),job(636,139,17)],
                 pi=[piece(-1),piece(0),piece(1)])
        layer=Layer(1,40,0,0,(),(),(),(),(),early=2)
        self.assertEqual(short_boundary(bus,layer,0)["second_ack"],340992)
        bus["pi"][2]["seen"]=3
        with self.assertRaisesRegex(ValueError,"observed HEAD"):
            short_boundary(bus,layer,0)
        bus["pi"][2]["seen"]=4
        bus["sd"][2]["sectors"]=25
        with self.assertRaisesRegex(ValueError,"extent"):
            short_boundary(bus,layer,0)

    def test_early_retry_after_first_miss(self):
        polls=[[0,350,["cpu"],"L1 early HEAD 48 · pending"],
               [32328,32678,["cpu"],"L1 early HEAD 48 · pending"],
               [35022,35372,["cpu"],"L1 early HEAD 48 · ready"]]
        prep=[[350,29707,["prep"],"L1 normalized input after short HEAD"]]
        self.assertEqual(early_slots(polls,prep,"L1",48),11)
        self.assertEqual(early_slots(polls[1:],[],"L1",48),0)
        with self.assertRaisesRegex(ValueError,"read group"):
            early_slots(polls,[],"L1",48)
        with self.assertRaisesRegex(ValueError,"pending HEAD"):
            early_slots(polls[:1],prep,"L1",48)
        with self.assertRaisesRegex(ValueError,"pending HEAD"):
            early_slots(polls,[[350,32329,["prep"],prep[0][3]]],"L1",48)

    def test_exact_cadence(self):
        self.assertEqual(ticks(46875), 100000)
        layer = bind(tiny(), 0)
        self.assertEqual(layer.period, (333, 6370))
        self.assertEqual(len(layer.descriptors), 40)
        self.assertEqual(sum(e[0] == 2 for e in layer.actions), 7)
        self.assertTrue(layer.render().startswith("59 40 "))

    def test_reject_changed_dependency(self):
        for field, index, key in (("pi", 55, "ack"), ("pi", 6, "required_head"),
                                  ("pi", 75, "file_byte_offset"), ("demand_jobs", 31, "cart"),
                                  ("publications", 4, "tail_before")):
            with self.subTest(field=field, key=key):
                data = tiny()
                data[field][index][key] += 1
                with self.assertRaises(ValueError):
                    bind(data, 0)

    def test_reducer_preserves_count_and_layer(self):
        layer = bind(tiny(), 2)
        keys = ("end head joined polls catchup requests jobs visible words active_pi adjacent "
                "early_posts joins wrap wrap_join cmds stops sd_bytes blocked last_join_delta "
                "minimum shortest shortest_cold max_join_slip posts visits first_head").split()
        fixture = dict(end={k: 0 for k in keys+ledger_score.ERRORS})
        with patch.object(ledger_score, "load", return_value=fixture):
            raw, summary = ledger_score.score([(None, "single", layer, m) for m in ("off", "half")])
        self.assertEqual(raw["layers"][2]["counts"], layer.counts)
        self.assertEqual(summary["metrics"]["cases"], 2)
        self.assertEqual(summary["metrics"]["half_delta_joined"], 0)

    def test_idle_keeps_gate_and_transition(self):
        data = tiny()
        prior = data["publications"][0]["published"]
        data["events"].append(dict(kind="gate", start=prior+526, end=prior+72396))
        layer = bind(data, 0)
        waits = [a for a in layer.actions if a[0] == 2]
        self.assertEqual(waits[0][6], ticks(prior+72396)-ticks(prior))
        self.assertTrue(0 < waits[0][6] < waits[0][2])
        self.assertEqual(waits[1][6], 0)

    def test_matched_work(self):
        layer = bind(tiny(), 0)
        equal_work(layer, replace(layer, counts=layer.counts+1))
        first = layer.actions[0]
        with self.assertRaisesRegex(ValueError, "publication fence"):
            equal_work(layer, replace(layer, actions=((*first[:-1], 128), *layer.actions[1:])))
        with self.assertRaisesRegex(ValueError, "changed bytes"):
            equal_work(layer, replace(layer, descriptors=layer.descriptors[1:]))

    def test_first_write_is_separate_from_prior_rx(self):
        src = dict(demand_jobs=[dict(rank=i) for i in range(4)], count=123,
                   pi=[dict(band=95, part=0, wire=[5, 9])])
        case = dict(sd=[dict(first=100*i+10, rx_first=100*i+1, rx=100*i+85, posted=p)
                        for i, p in enumerate([0, 74, 186, 251])],
                    pi=[dict(joined=13)], end=dict.fromkeys(
                        "joined head visible active_pi joins blocked polls catchup preserved_compute".split(), 0))
        row = edges(src, case)
        self.assertEqual((row["D_first_write"], row["D_lead"], row["D_prior_rx_lead"]),
                         (310, 59, 34))
        self.assertEqual((row["minimum_rx_lead"], row["late"]), (-1, 1))
        self.assertEqual((row["band95_join"], row["band95_carry"]), (13, 1))

    def test_prior_correction_must_be_attributed(self):
        before = dict(start={}, posts=[], reads=[], pi=[], sd=[],
                      end=dict.fromkeys("jobs requests words visits joins posts sd_bytes head "
                                        "joined polls visible active_pi catchup".split(), 0))
        same = dict(before, end=dict(before["end"], preserved_compute=0), idle=[])
        reference = dict(observed={"case": before})
        raw = dict(observed={"case": same})
        out = dict(metrics={})
        ledger_score.compare_prior(raw, out, reference)
        self.assertEqual(out["metrics"]["prior_identical"], 1)
        same["end"]["joined"] += 30
        with self.assertRaisesRegex(ValueError, "unexplained"):
            ledger_score.compare_prior(raw, out, reference)
        same["end"]["preserved_compute"] = 30
        ledger_score.compare_prior(raw, out, reference)
        self.assertEqual(out["prior_effects"]["case"]["delta"]["joined"], 30)

    def test_table_packing_and_order(self):
        entries = [228]*625
        entries[2*125+4*25+3*5] = 1 | (3 << 4) | (2 << 6)
        self.assertEqual(table_order(entries, [2, 4, 3, 0]), [1, 0, 3, 2])
        self.assertEqual(table_order(entries, [3, 0, 2, 1]), [0, 1, 2, 3])
        entries[0] = 0
        with self.assertRaisesRegex(ValueError, "permutation"):
            table_order(entries, [0]*4)

    def test_rank_boundary_and_byte_union(self):
        jobs = [dict(rank=r, file_sector=s, sectors=n) for r,s,n in
                ((0, 300, 55), (0, 355, 22), (1, 377, 88), (2, 550, 44))]
        self.assertEqual(boundary(dict(demand_jobs=jobs)), [1])
        layer = bind(tiny(), 0)
        records = tuple((0,j["sectors"],j["file_sector"],1) for j in jobs)
        self.assertEqual(ranges(replace(layer, descriptors=records[::-1])), [(300,465), (550,594)])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            ranges(replace(layer, descriptors=records+records[:1]))

    def test_fee_once(self):
        a = dict.fromkeys("joined head visible active_pi stops joins blocked catchup polls sd_bytes".split(), 0)
        b = dict(a, joined=-10000)
        self.assertAlmostEqual(compare(a, b, 512)["net_us"], -100+512/46.875)
        self.assertEqual(compare(a, b, 0)["net_us"], -100)

    def test_recut_preserves_sector_union(self):
        self.assertEqual(source_spans([(111,256), (367,191)]),
                         source_spans([(333,225), (111,222)]))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            source_spans([(111,256), (365,191)])

    def test_early_bytes_have_one_source(self):
        jobs = [(1024,111,0), (2048,256,131072)]
        self.assertEqual(owner(256, 28160, 1024*512+256, 1, jobs), 2)
        self.assertEqual(owner(300000, 128, 0, 1, jobs), 1)
        self.assertEqual(owner(300000, 128, 0, 0, jobs), 0)
        for start, addr, existing in [(256,1234,1), (56576,1024*512+56576,1), (0,1024*512,0)]:
            with self.assertRaises(ValueError):
                owner(start, 512, addr, existing, jobs)

    def test_quiet_keeps_poll_deadline_and_expert_read(self):
        layer = bind(tiny(), 2)
        z = (0,)*4
        body = (0, 128, 0, 0, 4, 0, 0, 1)
        example = replace(layer, early=1, fragments=(body, layer.fragments[0]),
                          actions=((0,0,0,500,0,1,0,*z), (3,0,25,200,0,0,0,*z),
                                   (2,0,50,333,1,1,50,*z), (3,1,0,200,1,0,0,*z)),
                          reference=((0,500), (525,725), (775,1108), (1108,1308)))
        control = quiet(example)
        self.assertEqual(control.reference[1], (775,1108))
        self.assertEqual(control.actions[1][2:7], (275,333,1,1,275))
        self.assertEqual(control.fragments, (layer.fragments[0],))
        self.assertEqual(control.actions[2][1], 0)

        delayed = deferred(example, 526)
        self.assertEqual([a[0] for a in delayed.actions], [3, 0, 2, 3])
        self.assertEqual(delayed.fragments, example.fragments)
        self.assertEqual(delayed.actions[0][2], 526)
        self.assertEqual(delayed.reference[0], (525, 725))
        self.assertEqual(delayed.actions[2][2:7], (275,333,1,1,275))
        self.assertEqual(delayed.reference[2], (1500,1833))
        with self.assertRaisesRegex(ValueError, "invalid projection"):
            deferred(example, 10)

    def test_cost_partition(self):
        # Seven one-tick posts, mandatory idle prelude, optional wait, one
        # direct poll, a catch-up period and a final six-tick PI operation.
        z = (0,)*4
        posts = [(0,k,0,1,0,1,0,*z) for k in range(8)]
        actions = (*posts, (2,0,5,1,1,1,3,*z), (1,1,2,1,0,0,0,*z),
                   (3,0,2,6,1,1,1,*z))
        layer = replace(bind(tiny(), 0), actions=actions, period=(1,3))
        data = dict(posts=[dict(action=i,start=i,end=i+1) for i in range(8)],
                    idle=[dict(action=8,start=8,end=14,required=3)],
                    reads=[dict(action=9,start=16,end=17,kind=1),
                           dict(action=10,start=22,end=23,kind=4)],
                    pi=[dict(action=10,rank=0,issue=23,launch=24,end=28,joined=29)])
        row = demand(data, layer)
        self.assertEqual([row[k] for k in ("wire","outside_wire","post","sample",
                                              "wait","catchup","other","total")],
                         [4, 2, 7, 1, 3, 4, 7, 28])
        data["idle"][0]["required"] = 2
        with self.assertRaisesRegex(ValueError, "unaccounted"):
            demand(data, layer)

    def test_separate_early_and_demand(self):
        sd = [dict(slot=(i+63)%64, lba=111*i, sectors=111, carried=i%2==0,
                   posted=0, rx=1, price=10+i) for i in range(4)]
        data = dict(sd=sd, end=dict(joins=2))
        row = split_boundaries(data, 2)
        self.assertEqual([row[k] for k in ("early_links","demand_links","linked_wraps",
                                            "early_ticks","potential_ticks")], [1,1,1,22,26])
        with self.assertRaisesRegex(ValueError,"carry crossed"):
            split_boundaries(data, 1)
        sd[1]["posted"] = 2
        with self.assertRaisesRegex(ValueError,"carry crossed"):
            split_boundaries(data, 2)

    def test_demand_hint_scope(self):
        layer = bind(tiny(), 0)
        for name, arm, entry in [("demand_only_trial","half",layer),
                                 ("demand_only_trial","off",replace(layer,early=8)),
                                 ("same_log","half",replace(layer,early=8))]:
            with self.assertRaisesRegex(ValueError,"invalid demand-only"):
                run_layer(None,name,entry,arm,demand_only=True)

    def test_endpoints_only_change_temporary_prefix(self):
        hot = (0, pack.SLATE[0], pack.SLATE[0]+168*512, pack.SLATE[1]+51*512)
        for mode, stop, head in (("stage611",636,2), ("finish12",666,1), ("finish13",722,1)):
            bound = pack.bind_staging((hot,(0,1,2,3),(),hot), mode)
            self.assertEqual(bound.ends,(611,558,0,611))
            self.assertEqual(pack.demand_edges(288,111,4,0,bound)[0][:3],(611,stop,775))
            self.assertEqual(pack.demand_edges(288,111,4,1,bound)[0][:3],(558,636,775))
            a = pack.rank_plan(288,111,hot,rank=0,release=bound)
            self.assertEqual([a[10][0],a[11][0]], [0,head])
            self.assertEqual([p[1] for p in a[11][1]], [256,28160])

    def test_guard_preserves_d_and_all_work(self):
        base = bind(tiny(),0)
        pieces = tuple((0,n,10,0,r,o,ack,0) for r in (0,3)
                       for n,o,ack in ((28160,312832,312576),(256,312576,340992)))
        reads = tuple((3,i,0,1,9,0,0,0,0,0,0) for i in range(4))
        new = replace(base,fragments=tuple((*p[:2],9,*p[3:]) for p in pieces),actions=reads)
        old = legacy(new,replace(base,fragments=pieces))
        self.assertEqual([p[2] for p in old.fragments],[10,10,9,9])
        self.assertEqual([a[4] for a in old.actions],[10,10,9,9])
        with self.assertRaisesRegex(ValueError,"HEAD intervention"):
            legacy(new,replace(base,fragments=(pieces[0][:5]+(0,0,0),*pieces[1:])))

    def test_merge_controls(self):
        from types import SimpleNamespace
        card = SimpleNamespace(dat=(180000,))
        first = tariff(card.dat[0],25)
        self.assertEqual(startup("wire",first,6000,card.dat[0]),first)
        self.assertEqual(startup("matched",first,6000,card.dat[0]),first+6054)
        self.assertEqual(startup("tariff",first,6000,card.dat[0]),tariff(card.dat[0],164))
        start = pack.SCRATCH+611*512
        actions = tuple((0,i,0,1400,0,n,0,0,0,0,0)
                        for i,n in [(0,8),(8,2),*((j,1) for j in range(10,16))])
        jobs = ((0,2,0,1),)*8+((start,25,1000,first),(start+25*512,139,1025,6000))+((0,2,0,1),)*6
        req = (3,0,0,1000,10,0,0,0,0,0,0)
        part = (start,28160,10,512000,0,312832,312576,0)
        base = replace(bind(tiny(),0),cursor=60,early=8,actions=(*actions,req),
                       fragments=(part,),descriptors=jobs)
        new, removed = merge(base,60,"wire",card)
        self.assertEqual(removed,(9,))
        self.assertEqual(new.descriptors[8],(start,164,1000,first))
        self.assertEqual((new.actions[1][5],new.actions[2][1],new.actions[-1][4],
                          new.fragments[0][2]),(1,9,9,9))
        split = (*jobs[:9],(start+25*512,139,1030,6000),*jobs[10:])
        with self.assertRaisesRegex(ValueError,"non-contiguous"):
            merge(replace(base,descriptors=split),60,"wire",card)
        watch = (*req[:4],9,*req[5:])
        with self.assertRaisesRegex(ValueError,"live consumer"):
            merge(replace(base,actions=(*actions,watch)),60,"wire",card)

    def test_error_after_wrap(self):
        layer=replace(bind(tiny(),0),cursor=55,early=8)
        failed=(9,0,0)
        row=dict(job=9,sector=0,reason=0,old_origin=55,slot=0,kept=9,origin=55,
                 tail=14,action=17,launch=200,snapshot=401,drain=605,reposted=2000,
                 written=512,accepted=512,received=512,errors=1,extra=1400,
                 early_pause=0,prior_seen=8,reads=1,ack0=111,ack1=0,ack2=0,ack3=0)
        polls=[dict(start=1,end=101,seen=8),dict(start=200,end=2000,returned=605,
                                                 action=17,seen=9,tail=14)]
        pi=[dict(rank=0,issue=111,joined=160,ack=111)]
        self.assertEqual(ledger_score.recovery(layer,failed,[row],polls,pi),row)
        for change in (dict(slot=1),dict(kept=10),dict(written=511),dict(ack0=112),
                       dict(errors=0),dict(origin=0)):
            with self.assertRaises(ValueError):
                ledger_score.recovery(layer,failed,[dict(row,**change)],polls,pi)
        pi[0]["joined"]=300
        with self.assertRaisesRegex(ValueError,"PI across restart"):
            ledger_score.recovery(layer,failed,[row],polls,pi)

    def test_overlap_sign(self):
        self.assertEqual(interaction(100,90,80,79),
                         dict(software_off=-10, software_on=-1, overlap=9))
        self.assertEqual(interaction(100,90,80,68)["overlap"], -2)

    def test_reject_misordered_status(self):
        data = tiny()
        data["head_reads"][0]["head"] = data["head_reads"][1]["head"]
        with self.assertRaisesRegex(ValueError, "bad wait"):
            bind(data, 0)
