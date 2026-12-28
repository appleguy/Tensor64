"""Small sector, lease and visibility checks for the physical V8 scorer."""
from itertools import pairwise, product
from unittest import TestCase

from . import v6_packed_experts as p
from .test_v6_event_cost import synthetic_clock
from .test_v6_search_adapter import model
from .v6_packed_replay import (ARMS, clock_equivalent, cold_mask, tariff_service, crossing_prices,
                               deferred_slots, issue_prices)
from .v6_packed_results import CLOCK, comparison, crossover
from .v6_pi_lookahead import InlineIssue, Policy, RankBridge, carry_groups, geometry, simulate
from .v6_schedule import BANDS, SECTOR, TOP, PI_PAGE_BYTES


class PackedExpertTest(TestCase):
    def test_complete_blocks_own_sector_overhang(self):
        for down,total,tail in ((288,1296,(135,136,135,135)),(420,1494,(147,198,197,197))):
            self.assertEqual(p.frontier(1424,down),755)
            self.assertEqual(p.frontier(2448,down),total)
            self.assertEqual(p.warm(136),(0,136,272,407,543))
            self.assertEqual(tuple(b-a for a,b in pairwise(p.cold(down,136,0)[-5:])),tail)
            for d,w in product(range(5),p.WIDTHS):
                cuts=p.cold(down,w,d)
                self.assertEqual(p.warm(w)[d],cuts[0])
                self.assertEqual(sum(b-a for a,b in pairwise(cuts))+cuts[0],total)
                self.assertEqual(cuts[-5],755)

    def test_real_capacity_preserves_all_other_owners(self):
        for arm in ARMS.values():
            slots=arm.slots()
            self.assertEqual(len(slots),69+arm.cap)
            if not arm.repack:
                self.assertEqual(slots[:69],tuple(p.PINS[:69]))
            self.assertTrue(all(a+arm.width*SECTOR<=b for a,b in pairwise(sorted(slots))))
            self.assertTrue(all(addr+arm.width*SECTOR<=p.SLATE[0] for addr in slots))
        for n,w,s,m in ((117,136,136,False),(177,136,136,True),(194,108,128,True)):
            with self.assertRaises(ValueError):
                p.bind_slots(n,w,s,repack=m)

    def test_seven_in_three(self):
        observed=frozenset(((27648,20480),(27648,13312)))
        for cap,moved,triples in ((124,0,0),(138,0,14),(193,0,0),(213,0,20),(219,12,26)):
            arms=ARMS[f"seven{cap}"].slots()
            self.assertEqual(sum(a!=b for a,b in zip(arms[:69],p.PINS[:69])),moved)
            left=[PI_PAGE_BYTES-a%PI_PAGE_BYTES for a in arms]
            self.assertEqual(sum(l<27648 for l in left),triples)
            self.assertEqual(sum(27648<l<2*27648 for l in left),triples)
            for addr in arms:
                req=p.rank_pieces(420,108,(addr,),False,"slots",observed)
                self.assertTrue(all(len(parts)==1 for _,parts in req))
        with self.assertRaises(ValueError):
            p.measured_slots(146,False)

    def test_keep_only_unchanged_starts(self):
        for cap in (193,213,219):
            arm=ARMS[f"seven{cap}"]
            self.assertEqual(deferred_slots(arm,"empty"),tuple(range(69)))
            self.assertEqual(deferred_slots(arm,"installed"),())
            stale=deferred_slots(arm,"existing")
            self.assertEqual(stale,tuple(i for i in range(18) if i%3) if cap==219 else ())
            self.assertTrue(all(addr==p.PINS[j] for j,addr in enumerate(arm.slots()[:69])
                                if j not in stale))
        with self.assertRaises(ValueError):
            deferred_slots(arm,"invalid")

    def test_tail_write_regions_exclude_all_six_extra_owners(self):
        original=ARMS["seven213"].slots()
        self.assertEqual(len(original),282)
        self.assertEqual(p.DENSE_END,0x2de0000)
        self.assertEqual(p.SCRATCH+1494*512,0x2ddac00)
        for mode in ("tail","pocket"):
            family=[ARMS[mode+str(cap)] for cap in range(213,220)]
            slots=family[-1].slots()
            self.assertEqual(slots[:282],original)
            self.assertEqual(len(slots),288)
            self.assertEqual(slots[282:],p.extra_slots(mode))
            for arm in family:
                self.assertEqual(arm.slots(),slots[:arm.cap+69])
                self.assertEqual(deferred_slots(arm,"existing"),())
            live=[(a,a+108*SECTOR) for a in slots[282:]]
            p.check_writer(mode,live,0)
            for old in ("native","slots","bands"):
                with self.assertRaises(ValueError):
                    p.check_writer(old,live,0)
                with self.assertRaises(ValueError):
                    p.check_writer(old,[],1)
                p.check_writer(old,[],0)
                with self.assertRaises(ValueError):
                    p.rank_pieces(420,108,(slots[-1],),False,old)
            for down,d in product((288,420),range(5)):
                jobs=p.scratch(down,108,d,mode)
                self.assertTrue(all(a+n<=lo or hi<=a for lo,hi in live for a,_,n in jobs))
                if mode=="tail":
                    self.assertEqual(max(a+n for a,_,n in jobs),p.SCRATCH+p.offsets(down)[-1])
                for start in slots[282:]:
                    owners=(start,*p.SLATE[:3])[:d]
                    rows=p.rank_pieces(down,108,owners,False,mode,False)
                    for band,(head,pieces) in enumerate(rows):
                        for addr,n,_,offset in pieces:
                            if offset<p.warm(108,mode)[d]*SECTOR:
                                continue
                            self.assertTrue(any(base<=addr and addr+n<=base+size and
                                                addr-base==offset-off
                                                for base,off,size in jobs[:head]))
                            if mode=="pocket":
                                self.assertEqual(len(pieces),1)
        with self.assertRaises(ValueError):
            p.tail_slots(220)
        with self.assertRaises(ValueError):
            p.rank_pieces(420,108,(p.DENSE_END+512,),False,"tail")

    def test_tail_reuse_preserves_observed_and_joined_fences(self):
        for mode in ("tail","pocket"):
            slots=p.extra_slots(mode)
            d=(4,1,3,0)
            owners=tuple((slots[r],*p.SLATE[2*r:2*r+3])[:n] for r,n in enumerate(d))
            for down in (420,288):
                pl,g=p.transfers(down,108,owners,0,mode,True)
                sd=tariff_service(model().services["resident1"],down,108,d,0,mode)
                args=dict(packed=g,placement=pl,timing=synthetic_clock(),redispatch=True,
                          inline=True,reentry=0,issue_cost=InlineIssue({},3),indexed=7,
                          detail=True,misses=3,miss_cost=128)
                row=simulate(sd,d,Policy(),**args,descriptor_cost=16)
                self.assertEqual(row["stats"]["descriptor_cost"],16*(40-sum(d)))
                self.assertEqual(row["stats"]["address_cost"],3*3+2*128)
                self.assertEqual(row["stats"]["miss_cost"],2*128)
                self.assertEqual(row["stats"]["address_misses"],2)
                for post,release in zip(row["posts"],pl.releases,strict=True):
                    self.assertGreaterEqual(post[3],release.head)
                    for r,minimum in release.fence:
                        before=max((t["ack"] for t in row["pi"] if t["band"]//BANDS==r
                                    and t["joined"]<=post[-2]),default=0)
                        self.assertGreaterEqual(before,minimum)
                with self.assertRaises(ValueError):
                    simulate(sd,d,Policy(),**dict(args,misses=8))
                with self.assertRaises(ValueError):
                    simulate(sd,d,Policy(),**args,descriptor_cost=-1)

    def test_address_line_scope(self):
        ids={a:i for i,a in enumerate(ARMS["tail219"].slots())}
        live=((p.TAIL[0],),(p.TAIL[1],),(p.TAIL[2],),(p.SLATE[1],))
        seen=set()
        self.assertEqual(cold_mask(live,ids,seen,"prompt"),5)
        self.assertEqual(cold_mask(live,ids,seen,"prompt"),0)
        self.assertEqual(cold_mask(live,ids,seen,"all"),7)
        self.assertEqual(cold_mask(live,ids,seen,"tail"),7)
        self.assertEqual(seen,{70,71})

    def test_durable_crossover_is_strict_and_charged_once(self):
        path=crossover([8,-3,-1,2],5)
        self.assertEqual((path["first"],path["durable"]),(1,4))
        self.assertIsNone(crossover([1,-1])["durable"])
        self.assertEqual(crossover([3,0])["durable"],1)
        for gains,toll in (([],0),([1],-1)):
            with self.assertRaises(ValueError):
                crossover(gains,toll)

    def test_cohort_and_comparison_accounting(self):
        def arm(*ticks):
            terms=dict.fromkeys((*CLOCK,"sync_service","carried_service",
                                 "early_sectors","demand_sectors","pi"),0)
            terms["exposed"]=sum(ticks)
            return dict(terms=terms,rows=[[t] for t in ticks])
        base,case=arm(20,20),arm(10,12)
        result=comparison([(0,1),(1,1)],base,case,tolls={"two":2})
        self.assertIsNone(result["later_ms"])
        self.assertAlmostEqual(result["cold_ms"]["two"],7/46875)
        with self.assertRaises(ValueError):
            comparison([(0,1),(0,3)],base,case)
        with self.assertRaises(ValueError):
            comparison([(0,1),(0,2)],base,arm(10))
        case["terms"]["exposed"]+=1
        with self.assertRaises(ValueError):
            comparison([(0,1),(0,2)],base,case)

    def test_same_head_and_exact_bytes(self):
        for down,d in product((288,420),range(5)):
            nominal=geometry((d,0,0,0),None)[1][:BANDS]
            for mode,width in (("native",136),("native",108),("native",128),
                               ("bands",108),("slots",108)):
                owners=tuple(p.SLATE[:d])
                rows=p.rank_pieces(down,width,owners,False,mode)
                self.assertEqual([x[0] for x in rows],[x[0] for x in nominal])
                cursor=0
                for i,(_,parts) in enumerate(rows):
                    if mode=="slots":
                        self.assertEqual(len(parts),1)
                    for addr,n,dest,off in parts:
                        self.assertEqual(off,cursor)
                        self.assertEqual(dest,off-p.offsets(down)[i])
                        self.assertEqual(addr//PI_PAGE_BYTES,(addr+n-1)//PI_PAGE_BYTES)
                        self.assertFalse((n|addr|dest)&7)
                        cursor+=n
                self.assertEqual(cursor,p.offsets(down)[-1])

    def test_no_live_owners_in_last_page_padding(self):
        self.assertEqual(p.LIMIT-p.SCRATCH,2448*SECTOR)
        self.assertGreater(9*256+210,2448)
        for down,d in product((288,420),range(5)):
            for addr,off,n in p.scratch(down,108,d,"slots"):
                self.assertLessEqual(addr+n,p.LIMIT)
                self.assertEqual((addr-p.SCRATCH)%PI_PAGE_BYTES,0)
            cuts=p.cold(down,108,d,"slots")
            self.assertEqual(cuts[-5],702)
            self.assertEqual(cuts[1]-cuts[0],54)
        self.assertEqual(p.scratch(420,108,0,"slots")[-1][0],p.SCRATCH)
        self.assertEqual(p.scratch(420,108,0,"slots")[-1][2],210*SECTOR)

    def test_seam_and_hit(self):
        owners=((p.FIRST+232*SECTOR,), (p.FIRST+2*PI_PAGE_BYTES+232*SECTOR,),
                (p.SLATE[0],),())
        pl,g=p.transfers(420,136,owners,0)
        self.assertEqual([t[1] for t in g.rows[BANDS][1]],[24*512,30*512])
        self.assertEqual(p.bridge_mask(g,0),2)
        _,hit=p.transfers(420,136,owners,2)
        self.assertEqual(hit.rows[BANDS][1],((None,27648,0,0),))
        self.assertEqual(p.bridge_mask(hit,2),2)
        self.assertEqual(pl.releases[1].fence,((0,755*512),))

    def test_reissue_only_inside_an_observed_owner(self):
        # Band 2 crosses out of a retained first page. A single LENGTH
        # cannot turn those two sources into a contiguous request.
        owners=(p.FIRST+232*SECTOR,)
        plain=p.rank_pieces(420,136,owners)
        auto=p.rank_pieces(420,136,owners,reissue=True)
        self.assertEqual([h for h,_ in plain],[h for h,_ in auto])
        self.assertEqual(len(plain[0][1]),2)
        self.assertEqual(len(auto[0][1]),1)
        self.assertEqual([v[1] for v in auto[2][1]],[14336,13312])
        self.assertEqual(len(plain[19][1]),2)
        self.assertEqual(len(auto[19][1]),1)
        with self.assertRaises(ValueError):
            p.rank_pieces(288,136,(p.CART["usb"][0]-16,),reissue=True)

    def test_crossing_price_is_shape_specific(self):
        data={"27648/20480":{"cross_minus_plain":{"median_interval":[-2,63.5],
                                                   "wire":{"n":4,"median":31.75}}}}
        prices=[crossing_prices(data,edge) for edge in ("early","center","late")]
        self.assertEqual([p[27648,20480] for p in prices],[0,32,64])
        covered=p.rank_pieces(420,136,(),reissue=frozenset(prices[1]))
        manual=p.rank_pieces(420,136,())
        self.assertEqual([i for i in range(BANDS) if manual[i]!=covered[i]],[4])
        self.assertEqual(len(covered[4][1]),1)
        self.assertEqual(len(covered[9][1]),2)
        with self.assertRaises(ValueError):
            crossing_prices({},"center")

    def test_auto_and_page_slots_issue_the_same_whole_bands(self):
        for down,d in product((288,420),range(5)):
            owners=p.SLATE[:d]
            auto=p.rank_pieces(down,108,owners,False,"bands",True)
            manual=p.rank_pieces(down,108,owners,False,"slots",False)
            shape=lambda rows:[(h,[x[1:] for x in parts]) for h,parts in rows]
            self.assertEqual(shape(auto),shape(manual))

    def test_same_service_for_equal_page_phase(self):
        # An identity-rate sensitivity may group physical addresses only when
        # no individual CPU request or release time would change.
        for w,phase,mode in product((108,136),range(0,256,8),p.MODES):
            if w!=108 and mode!="native":
                continue
            slots=((p.FIRST+phase*SECTOR,p.SLATE[0]),(p.SLATE[1],),(),())
            def topology(slots):
                placement,plan=p.transfers(288,w,slots,0,mode)
                return placement,[(h,[t[1:] for t in parts]) for h,parts in plan.rows]
            self.assertEqual(topology(slots),topology(clock_equivalent(slots,w)))

    def test_grouped_carry_budget(self):
        for widths in ((1,9999),(4096,23552),(1,2,9000),(510,1020,80),(10,)*8):
            parts=[(0,n) for n in widths]
            for first in range(len(parts)):
                plan=list(carry_groups(parts,first,41321))
                self.assertEqual(plan[0][0],first)
                self.assertEqual(sorted(k for k,t in plan),list(range(len(parts))))
                self.assertEqual(sum(t for k,t in plan),41321)
                self.assertGreaterEqual(min(t for k,t in plan),41321//8)

    def test_two_serial_launches_share_one_consumer(self):
        d=(1,1,1,1)
        owners=tuple((addr,) for addr in p.SLATE[:4])
        place,plan=p.transfers(420,136,owners,0,reissue=True)
        service=tariff_service(model().services["resident1"],420,136,d,0)
        clock=synthetic_clock()
        def trial(fee,inline=False):
            return simulate(service,d,Policy(longer=True),packed=plan,placement=place,
                            timing=clock,detail=True,reentry=fee,redispatch=True,inline=inline)
        base,extra,inner=trial(None),trial(284),trial(284,True)
        self.assertGreater(inner["stats"]["reentries"],0)
        for a,b in pairwise(inner["pi"]):
            if b["overlap"]=="continuation":
                self.assertEqual(a["band"],b["band"])
                self.assertEqual(a["head"],b["head"])
                self.assertEqual(b["issue"]-a["joined"],284)
        with self.assertRaises(ValueError):
            trial(None,True)
        self.assertGreater(extra["stats"]["reentries"],0)
        self.assertEqual(extra["stats"]["reentry_fee"],284*extra["stats"]["reentries"])
        for var in (base,extra,inner):
            self.assertEqual(var["stats"]["sync_bytes"]+var["stats"]["carried_bytes"],
                             4*1494*512)
            self.assertTrue(all(a["joined"]<=b["issue"] for a,b in pairwise(var["pi"])))
            self.assertTrue(all(t["need"]<=t["head"] for t in var["pi"]))
            self.assertEqual(var["pi"][-1]["ack"],1494*512)
        groups={}
        for event,key,gap,elapsed in extra["timeline"]:
            if event=="carry":
                groups.setdefault(key[0],[]).append(key[-1])
        self.assertTrue(any(len(v)>1 for v in groups.values()))
        self.assertTrue(all(sum(v)==62400 for v in groups.values()))
        with self.assertRaises(ValueError):
            trial(-1)

    def test_issue_evidence_and_ineligible_shapes(self):
        prices=dict(low=22.5,center=23.25,high=24)
        flat=dict(n=64,mean=28,p95=70)
        keys=["14336","1024","14848","1536"]
        data=dict(view=dict(width=320),words=6193152,starts=1408,
                  price=dict(lookup=dict(low=2.5,center=3,high=3),second=dict.fromkeys(keys,prices)),
                  whole=dict(lookup=dict(all=dict(n=192,mean=9,p95=168))),
                  by_left={k:dict(second=dict(all=flat)) for k in keys})
        cost=issue_prices(data,"center")
        self.assertEqual((cost.lookup,cost.second[27648,14336]),(3,23))
        self.assertEqual(issue_prices(data,"direct").lookup,0)
        self.assertEqual(issue_prices(data,"lookup").second,{})
        self.assertEqual(issue_prices(data,"tail").second[27648,1024],70)
        self.assertEqual(issue_prices(data,"mean").lookup,9)
        def probe(a,b,first=0,n=14336):
            parts=((a,n,0,0),(b,27648-n,n,n))
            return cost.ports(parts,first,(73,109,62400,45))
        self.assertEqual(probe(0,PI_PAGE_BYTES),((73,109,23),(0,0,45)))
        self.assertIsNone(probe(0,PI_PAGE_BYTES,1))
        self.assertIsNone(probe(0,14336))
        self.assertIsNone(probe(0,2*PI_PAGE_BYTES-512))
        self.assertIsNone(probe(PI_PAGE_BYTES-512,2*PI_PAGE_BYTES))
        self.assertIsNone(probe(0,PI_PAGE_BYTES,n=512))
        data["price"]["second"].pop("1024")
        with self.assertRaises(ValueError):
            issue_prices(data,"center")

    def test_handoff_instead_of_extra_carry(self):
        d=(1,1,1,1)
        owners=tuple((addr,) for addr in p.SLATE[:4])
        place,plan=p.transfers(420,136,owners,0,reissue=True)
        service=tariff_service(model().services["resident1"],420,136,d,0)
        clock=synthetic_clock()
        cost=InlineIssue({(27648,14336):23},3)
        def trial(cost,fee=0,indexed=15):
            return simulate(service,d,Policy(),timing=clock,packed=plan,placement=place,
                            detail=True,reentry=fee,inline=True,redispatch=True,
                            issue_cost=cost,indexed=indexed)
        calibrated=trial(cost)
        old=trial(None,indexed=0)
        self.assertEqual(calibrated["stats"]["address_reads"],4)
        self.assertEqual(calibrated["stats"]["address_cost"],12)
        self.assertEqual(calibrated["stats"]["matched_second"],4)
        self.assertEqual(calibrated["stats"]["second_cost"],4*23)
        self.assertEqual(calibrated["stats"]["work"],old["stats"]["work"])
        self.assertEqual(calibrated["stats"]["carried_service"],old["stats"]["carried_service"])
        self.assertEqual(calibrated["pi"][-1]["ack"],1494*512)
        first,second=calibrated["pi"][2:4]
        self.assertEqual(first["head"],second["head"])
        self.assertEqual(first["joined"],second["issue"])
        self.assertEqual(second["joined"]-first["issue"],109+62400+23+45)
        self.assertEqual(old["pi"][3]["joined"]-old["pi"][2]["issue"],2*(109+45)+62400)
        with self.assertRaises(ValueError):
            trial(cost,fee=23)
        with self.assertRaises(ValueError):
            trial(None)
        # A late first fragment must delay the next issue, and a long second
        # transfer must still fence the consumer even with a cheap handoff.
        clock.wire.update({14336:41000,13312:42000})
        late=trial(cost)
        a,b=late["pi"][2:4]
        self.assertEqual(a["joined"],a["finish"]+23)
        self.assertEqual(b["issue"],a["joined"])
        self.assertEqual(b["joined"],b["finish"]+45)
        self.assertEqual(b["joined"]-a["issue"],73+41000+23+42000+45)
        # Pay the post-LEN sensitivity only where its work is exposed.
        after=trial(InlineIssue(cost.second,3,True))
        a,b=after["pi"][2:4]
        self.assertEqual(b["joined"]-a["issue"],73+41000+42000+45)

    def test_terminal_and_published_writes(self):
        service=model().services["resident1"]
        d=(3,2,0,1)
        addresses=(p.SLATE[:3],p.SLATE[3:5],(),p.SLATE[5:6])
        clock=synthetic_clock()
        for down in (288,420):
            for mode in ("native","slots"):
                sd=tariff_service(service,down,108,d,0,mode)
                pl,g=p.transfers(down,108,addresses,0,mode)
                bridge=RankBridge(mask=p.bridge_mask(g,0))
                def run(detail):
                    return simulate(sd,d,Policy(longer=True),packed=g,placement=pl,
                                    timing=clock,bridge=bridge,detail=detail,redispatch=True)
                row=run(True)
                self.assertEqual(row["ticks"],run(False)["ticks"])
                self.assertEqual(row["stats"]["terminal_window"],clock.consume[-1])
                self.assertEqual(row["pi"][-1]["ack"],g.bundle_bytes)
                self.assertEqual(row["stats"]["warm_bridge"],2)
                self.assertEqual(sum(t["size"] for t in row["pi"]),TOP*g.bundle_bytes)
                for post,release in zip(row["posts"],pl.releases,strict=True):
                    self.assertGreaterEqual(post[3],release.head)
                    for r,minimum in release.fence:
                        ack=max((t["ack"] for t in row["pi"] if t["band"]//BANDS==r and
                                 t["joined"]<=post[-2]),default=0)
                        self.assertGreaterEqual(ack,minimum)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.37
