import unittest

from .test_v6_search_adapter import model
from .tinybrain_v6 import LINKED_CONTEXT
from .v6_prefetch_table import LOOKUP, PATCH, SAVE
from .v6_vi import BAND, HALF, MIB, ORIGINS, PERIOD, QUARTETS, Placement, choices
from .v6_window import ATTENTION, attention

FIT = dict(slope=.91, intercept=83., phase=(148,402), extra=.05)
LOW, HIGH = QUARTETS
NEAR, FAR = ORIGINS
ARENAS = ((MIB-16,4*MIB),)


class ViPlacementTest(unittest.TestCase):
    def test_only_guarded_disjoint_pairs_with_observed_addresses(self):
        pairs = list(choices(FIT, NEAR, LOW+HIGH, ARENAS))
        self.assertEqual(len(pairs),56)
        self.assertTrue(all(p.matched for p in pairs))
        self.assertEqual(list(choices(FIT, NEAR, LOW[:2], ((MIB,2*MIB),))),[])
        for addr in (LOW[0]+8, LOW[0]+BAND, LOW[1]+1, NEAR-8, 4*MIB-BAND):
            with self.assertRaises(ValueError):
                Placement(FIT, NEAR, (LOW[0],addr), ARENAS, prior=True)
        for addr,origin in ((LOW[2]+8,NEAR),(HIGH[0],3*MIB)):
            with self.assertRaisesRegex(ValueError,"prior"):
                Placement(FIT,origin,(LOW[0],addr),ARENAS)
            self.assertFalse(Placement(FIT,origin,(LOW[0],addr),ARENAS,prior=True).matched)

    def test_partial_mib_periodicity_and_phase_edges(self):
        near = Placement(FIT, NEAR, HIGH[:2], ARENAS)
        far = Placement(FIT, FAR, HIGH[:2], ARENAS)
        for t in (196*HALF,196*HALF+PERIOD):
            self.assertAlmostEqual(near.surcharge(t,HIGH[0]-1024,2048),1024*.05)
            self.assertAlmostEqual(near.surcharge(t,3*MIB-512,2048),512*.05)
            self.assertAlmostEqual(far.surcharge(t,HIGH[0],BAND),0)
        self.assertAlmostEqual(near.surcharge(430*HALF,HIGH[0],BAND),0)
        part = near.surcharge(400*HALF,HIGH[0],BAND)
        self.assertGreater(part,0)
        self.assertLess(part,BAND*.05)

    def test_real_launch_phase_and_fragment_offsets(self):
        p = Placement(FIT, NEAR, HIGH[:2], ARENAS)
        pi = model().transport["resident1"]
        phase = 196*HALF
        base = attention(0,pi)
        placed = attention(0,pi,placement=p,phase_count=phase)
        self.assertGreater(placed["transfers"][0]["extra"],0)
        self.assertGreater(placed["transfers"][1]["wire"],base["transfers"][1]["wire"])
        for row in placed["transfers"]:
            band,offset = divmod(row["address"]-ATTENTION,BAND)
            self.assertEqual(row["ram"],HIGH[band%2]+offset)
            self.assertEqual(row["phase_count"],phase+row["wire"]-pi["after_length"])
        with self.assertRaisesRegex(ValueError,"wire rates"):
            attention(0,dict(pi,wire_rates={ATTENTION:1}),placement=p)

    def test_propagate_only_elapsed_time_through_ring_and_hosts(self):
        service = "resident1"
        plain = model()
        fold = plain.fold(0,(0,)*12)
        plan = dict(pool="full_usb", methods=["table128"]*12, counts=[8]*12, first=62)
        baseline = plain.replay(fold,plan,service)
        start = 196*HALF
        dynamic = dict(plan,entry_counts=[start,430*HALF])
        p = Placement(FIT,FAR,HIGH[:2],ARENAS)
        far = model(placement=p)
        replay = far.replay(fold,dynamic,service)
        self.assertEqual(replay["rdram"],baseline["rdram"]+p.reserved)
        for key in ("ticks","wraps","observed","posted","useful_bytes","wasted_bytes"):
            self.assertEqual(replay[key],baseline[key])
        a,b = replay["layers"][0][:2]
        lookup = fold["steps"][0]["lookup"]["table128"] - SAVE
        post = far.services[service].post[0]
        self.assertEqual(a["entry_count"], start+lookup+LOOKUP+8*PATCH+post+far.wrap_cost)
        self.assertEqual(b["entry_count"], a["entry_count"]+a["ticks"]-far.wrap_cost)
        for bad in ([], [start,-1]):
            with self.assertRaisesRegex(ValueError,"entry Count"):
                far.replay(fold,dict(plan,entry_counts=bad),service)
        with self.assertRaisesRegex(ValueError,"entry Count"):
            plain.replay(fold,dynamic,service)
        huge = Placement(FIT,FAR,HIGH[:2],ARENAS,frame_bytes=MIB)
        with self.assertRaisesRegex(ValueError,"capacity"):
            model(placement=huge, allocation_context=LINKED_CONTEXT).replay(fold,dynamic,service)
        model(placement=huge).replay(fold,dynamic,service)
        oversized = Placement(FIT,FAR,HIGH[:2],ARENAS,frame_bytes=4*MIB)
        with self.assertRaisesRegex(ValueError,"capacity"):
            model(placement=oversized).replay(fold,dynamic,service)
