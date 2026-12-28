"""Small deterministic leases and calendars. No device or timing donors."""
import unittest
from . import v6_cache_search as cs
from . import v6_cache_audit as ca


def fake():
    positions=[]
    for fold in range(2):
        for step in range(1,6):
            group = [(0,1,2,3),(1,2,3,4),(1,3,8,5),(0,3,8,5),(4,2,1,3)][step-1]
            positions.append((fold,step,[(group,[2,1,0,1],8) for _ in range(12)]))
    return dict(positions=positions,training=positions,
                layout=[dict(gate=432,up=432,down=288)]*12,sizing={"head_band":80640})


class CacheAudit(unittest.TestCase):
    def test_hot_first_line(self):
        for kind in (288,420):
            stride,n,parts = cs.shapes("band",kind)
            self.assertEqual((stride,n),(ca.LINE,ca.LINE))
            self.assertEqual(parts,((0,52224,0,27648),))
        self.assertEqual(cs.shapes("band",0)[1],52224)

    def test_capacity_rounding(self):
        a,b=ca.allocation(3),ca.allocation(4)
        self.assertEqual((a["lines"],b["lines"]),(105,102))
        self.assertEqual((a["spare"],b["spare"]),(256,2560))
        self.assertEqual(a["controller"][1],a["persistent"][0])
        self.assertEqual(a["end_spare"],352)
        self.assertEqual(a["expired"][0],a["stage"][1])
        self.assertLess(ca.allocation(3,True)["lines"],a["lines"])
        self.assertEqual(ca.allocation(3,True)["start"]%4096,0)
        self.assertIsNone(cs.allocation(cs.Plan(40,0),ca.BAND))
        with self.assertRaises(ValueError):
            ca.allocation(3,pool=cs.TAG_BASE)

    def test_cache_owners(self):
        for mode in ("layer","static","global","admit","exposure"):
            _,normal,rows=ca.history(fake(),mode,3)
            _,remap,other=ca.history(fake(),mode,3,swap=True)
            self.assertEqual(normal["totals"],remap["totals"])
            self.assertEqual([x[:-1] for x in rows],[x[:-1] for x in other])
            self.assertEqual(sum(x[-1]==cs.PROMPT_BASE for x in other),
                             normal["totals"]["slot0_fills"])
            self.assertEqual(normal["totals"]["hits"],sum(p[5] for p in rows))
            self.assertGreater(normal["totals"]["fills"],0)
            last = {}
            for fold,layer,key,start,rank,hits,end,evict,slot,addr in rows:
                self.assertLessEqual(last.get((fold,slot),0),start)
                last[fold,slot]=evict or 999
                self.assertLess((end or start),evict or 999)
                self.assertEqual(addr,normal["capacity"]["start"]+ca.LINE*slot)

    def test_head_only_uses_no_expert_controller(self):
        visits, detail, log = ca.history(fake(),"exposure",39)
        self.assertFalse(log)
        self.assertEqual(detail["totals"]["control_count"], 0)
        self.assertEqual(detail["capacity"]["spare"], 256)
        self.assertEqual(len(visits),10)

    def test_never_evict_an_active_rank(self):
        log=[]
        l=cs.Lines("layer",4*12,(1,)*12,[(i,0) for i in range(12)],log)
        self.assertEqual(l.step(0,[0,1,2,3],1),(0,15,0))
        self.assertEqual(l.step(0,[4,0,1,2],2),(14,1,1))
        self.assertEqual(log[-1][7],log[3][7])
        self.assertEqual(log[3][6],2)
        self.assertEqual(l.step(0,[4,0,1,2],3),(15,0,0))

    def test_frequency_and_aging(self):
        l=cs.Lines("exposure",4*12,(1,)*12,[(i,0) for i in range(12)])
        for _ in range(128):
            l.step(0,[0,1,2,3],depths=(0,0,1,1))
        self.assertTrue(64<=l.frequencies[0][0]<=128)
        self.assertLess(l.frequencies[0][2],l.frequencies[0][1])

    def test_match_never_counts_hit_and_bridge(self):
        self.assertEqual(ca.mask_for((3,3,0,1),0),5)
        self.assertEqual(ca.mask_for((3,3,0,1),8),1)
        self.assertEqual(ca.mask_for((3,3,0,1),15),0)

    def test_partial_bank_and_outside_width(self):
        self.assertEqual(ca.overlap(0x803ff000,ca.LINE,3),4096)
        self.assertEqual(ca.overlap(0x803ff000,ca.LINE,4),ca.LINE-4096)
        self.assertEqual(ca.overlap(0x803ff000,ca.LINE,0),0)
        s,l=880,3700
        self.assertEqual(ca.price((s,l),512),s/16384)
        self.assertEqual(ca.price((s,l),80640),l/65536)
        for k,n in enumerate((27648,52224,80640)):
            self.assertAlmostEqual(ca.price((800,1600,2500),n)*n,(800,1600,2500)[k])

    def test_terminal_needs_observed_read_and_ack(self):
        row = dict(jobs=31, ticks=130,pi=[dict(band=111,ack=2448,joined=10)],
                   timeline=[("consume",(111,),10,100),("end",(),20,0)],
                   reads=[(2,6,31)],posts=[])
        self.assertEqual(ca.last_window(row),(100,20))
        self.assertEqual(ca.last_window(dict(row, reads=[(2,6,30)])),(0,0))
        self.assertEqual(ca.last_window(dict(row, posts=[(0,0,20,23)])),(0,0))
        row["pi"][0]["ack"]=2447
        with self.assertRaises(ValueError):
            ca.last_window(row)

    def test_selector_revisits_changing_fit(self):
        space=((0,1),(0,1),((0,"av_exit"),),("none","band_layer"),("suffix",))
        def value(p):
            return 4*p.persistent + 7*p.temporary + (10-6*p.persistent)*(p.policy!="none")
        first,final,grid,log=cs.selector(space,value)
        self.assertLess(value(first),value(final))
        self.assertEqual(final,grid)
        self.assertGreater(len(log),10)
