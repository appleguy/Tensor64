"""Independent tiny schedules with exactly known gaps and join exposure."""
import unittest

from . import v6_attribution as va
from . import v6_signed_readout as signed


def example():
    return dict(id="b", step=1, live=3, hz=1000, ticks=16, readout_start=16,
                layers=[dict(layer=0,start=0,expert=0,expert_end=16,end=16,keys=[3,0])],
                spans=[[0,2,["cpu"],"L0 Publish 2 SD jobs"],
                       [2,5,["sd"],"L0 HEAD 1 · expert 3 · 2 sectors"],
                       [6,8,["sd"],"L0 HEAD 2 · expert 0 · 1 sectors"],
                       [8,9,["cpu"],"L0 Observed HEAD 2"],
                       [9,12,["pi"],"transfer"],[9,13,["consumer"],"mixed"],
                       [10,14,["pi_owner"],"fence"],
                       [13,14,["cpu","rsp"],"joint"]],
                waits=[dict(start=2,end=8,resource="cpu",task="input",blocked_by="sd",
                            cause="SD transfer pending",release=9,required_head=2)])


def output():
    return dict(ticks=21, hz=1000,readout_start=0, waits=[],
                readout=dict(requests=2, signed=True, workload="strips", pi_bytes=24),
                spans=[[0,11,["pi"],"Output 0 · 1 rows successor transfer estimate"],
                       [0,10,["consumer"],"Output 0 · 1 rows signed strips reduction and SP joins"],
                       [10,11,["cpu"],"Output 0 · 1 rows update best"],
                       [11,20,["consumer"],"Output 1 · 1 rows signed dual reduction and SP joins"],
                       [20,21,["cpu"],"Output 1 · 1 rows update best"]])


class AttributionTest(unittest.TestCase):
    def test_partition_publication_and_owner_overlap(self):
        windows = []
        x = va.account(example(),intervals=windows.append)
        self.assertEqual(sum(w["end"]-w["start"] for w in windows),16)
        for lane in va.LANES:
            self.assertEqual(sum(x["totals"][lane].values()),16)
        self.assertEqual(x["totals"]["foreground"]["unknown"],2)
        self.assertEqual(x["totals"]["pi"]["owner_only"],2)
        self.assertEqual(x["totals"]["sd_wait_path"],
                         {"earlier FIFO job in service":3,"required job in service":2,
                          "no simultaneous SD interval":1})
        self.assertEqual(x["totals"]["sd"]["posted_await_service"],1)
        self.assertEqual(x["totals"]["sd"]["await_publication"],2)
        self.assertEqual(x["totals"]["sp_dma"]["bundled"],4)
        self.assertEqual(x["demand"]["linked_bytes"],1536)

    def test_concurrent_wait_does_not_double_charge(self):
        t = example()
        t["waits"].append(dict(start=7,end=9,resource="consumer",task="output",
                               blocked_by="pi",cause="join",release=9))
        totals = va.account(t)["totals"]
        self.assertEqual(totals["foreground"]["wait_multiple"],1)
        self.assertEqual(totals["concurrent_wait"]["consumer · join"],2)
        self.assertEqual(sum(totals["foreground"].values()),16)
        self.assertEqual(totals["rdram"],{"unobserved":16})
        t["waits"][1].update(start=8,end=10,release=10)
        with self.assertRaisesRegex(ValueError,"own wait"):
            va.account(t)

    def test_account_for_wait_when_earlier_consumer_exposes_pi(self):
        r = va.readout_probe(output())["results"]
        self.assertEqual(r["pi"]["wall_saved_ms"],0)
        self.assertEqual(r["pi"]["freed_pi_ms"],1)
        self.assertEqual(r["consumer"]["additional_join_wait_ms"],1)
        self.assertEqual(r["both"]["wall_saved_ms"],2)
        self.assertEqual(r["interaction_ms"],1)

    def test_incomplete_menu_never_manufactures_a_cause(self):
        t = example()
        t["spans"][0][3]="unknown host"
        self.assertEqual(va.account(t)["demand"]["linked_posts"],0)
        t["spans"][0][3]="L0 Publish 2 SD jobs"
        t["spans"][0][1]=4
        with self.assertRaisesRegex(ValueError,"publication"):
            va.account(t)

    def test_compare_refuses_route_drift_but_keeps_hidden_gains(self):
        a,b=example(),example()
        b["spans"][4][1]-=1
        result=va.compare(a,b)
        self.assertEqual(result["wall_saved_ms"],0)
        self.assertEqual(result["ms_removed"]["pi"]["transfer_interval"],1)
        b["layers"][0]["keys"].reverse()
        with self.assertRaisesRegex(ValueError,"routes"):
            va.compare(a,b)

    def test_rebuild_after_terminal_replacement(self):
        t=example()
        t.update(hz=46875000,coverage_note="",arm="fixture",attribution={"wall_ms":99})
        plan=dict(count=2, spans=[[0,2,["cpu"],"pick"]],stats=dict(workload="tiny"),evidence="")
        changed=signed.replace_trace(t,dict(count=0),plan)
        self.assertAlmostEqual(changed["attribution"]["wall_ms"],18/46875)
        self.assertEqual(t["attribution"]["wall_ms"],99)

    def test_bad_clock_overlap_and_unknown_lane(self):
        for s in ([0,1,["gpu"],"wrong"],[1,5,["cpu"],"double"],[15,17,["cpu"],"past end"]):
            d=example()
            d["spans"].append(s)
            with self.assertRaises(ValueError):
                va.account(d)

    def test_synchronous_boundary_offers_only_one_fragment(self):
        t = example()
        t["spans"] = [
            [0,1,["cpu"],"L0 Observed HEAD 8"],
            [1,3,["consumer"],"L0 rank 0 · dn6 · band 26 · CPU, RSP and SP DMA"],
            [3,6,["consumer"],"L0 rank 0 · dn6 · band 27 · CPU, RSP and SP DMA"],
            [6,7,["cpu"],"L0 Observed HEAD 8"],
            [7,10,["pi"],"L0 B28 · 1024 B · prefix · slot 0 · synchronous service including host"],
            [10,16,["pi"],"L0 B28 · 2048 B · prefix · slot 0 · synchronous service including host"],
            [8,15,["sd"],"background"]]
        t["waits"] = [dict(start=a,end=b,release=b,resource="consumer",task="piece",
                           blocked_by="pi",cause="Synchronous read must join before use")
                      for a,b in ((7,10),(10,16))]
        def gates():
            return va.account(t)["synchronous_pi"]
        x = gates()
        self.assertEqual(x["by_gate"]["rank_entry_policy"]["ms"],9)
        self.assertEqual([p["envelope_ms"] for p in x["first_fragment_candidates"]],[3])
        self.assertTrue(x["first_fragment_candidates"][0]["excluded_by_whole_band_rule"])
        self.assertEqual(x["parallel_sd_ms"]["demand_service"],7)
        t["spans"][3][3] = "L0 Observed HEAD 9"
        self.assertEqual(gates()["by_gate"]["missing_clocks"]["ms"],9)
        t["waits"][0]["pi_piece"] = dict(layer=0,band=28,size=1024,slot=0,head=9,required_head=9)
        self.assertEqual(gates()["by_gate"]["source_HEAD"]["ms"],9)
        t["waits"][0]["pi_piece"]["prior_band"] = 27
        self.assertEqual(gates()["by_gate"]["destination_live"]["ms"],9)
        t["waits"][0]["pi_piece"]["head"] = 8
        with self.assertRaisesRegex(ValueError,"before required HEAD"):
            gates()

    def test_prior_wire_hidden_once_across_consumer_slices(self):
        t = example()
        t["spans"] = [
            [0,2,["consumer"],"L0 rank 0 · gate4 · band 0 · CPU, RSP and SP DMA"],
            [2,11,["pi"],"L0 B2 · 512 B · scratch · slot 0 · prefetch"],
            [3,5,["consumer"],"L0 rank 0 · gate4 · band 1 · CPU, RSP and SP DMA"],
            [6,11,["consumer"],"L0 rank 0 · gate4 · band 1 · CPU, RSP and SP DMA"],
            [11,12,["cpu"],"L0 PI join · ACK 512 B"],
            [12,16,["pi"],"L0 B2 · 1024 B · scratch · slot 0 · synchronous service including host"]]
        t["waits"] = [dict(start=12,end=16,release=16,resource="consumer",task="piece",
                           blocked_by="pi",cause="Synchronous read must join before use")]
        x = va.account(t)["synchronous_pi"]
        self.assertEqual(x["by_gate"]["prior_pi_join_restore"]["ms"],4)
        self.assertEqual(x["carried_inside_consumer_ms"],7)

    def test_suite_uses_later_only_and_rejects_wrong_policy(self):
        t=output()
        t.update(reader="body",arm="a/d/replay",policy="live",id="b",step=1,live=6)
        arm=dict(turns=[dict(id="b",prompt=5,generated=3,reason="eos",steps=2,
                             turn_ms=100,prefill_ms=60,decode_ms=40)])
        data=dict(heads={"32000":dict(strips=dict(count=21,stats=dict(t["readout"],tail=1)))},
                  policy="live",results=dict(body=dict(donors=dict(d=dict(arms=dict(strips=arm,fixed=arm))))))
        t["readout"]["tail"]=1
        self.assertEqual(va.suite(t,data)["probe_later_only"]["both"]["mean_saved_s"],.004)
        with self.assertRaisesRegex(ValueError,"prediction absent"):
            va.suite(dict(t,live=7),data)
        data["policy"]="other"
        with self.assertRaisesRegex(ValueError,"policy"):
            va.suite(t,data)
