"""Synthetic foreground clocks. Keep overlapping claims out of wall sums."""
import unittest
from unittest.mock import patch

if __package__:
    from . import score
else:
    import score


def example(deferred):
    # Both arms have exactly equal wall. Moving the first scan makes the
    # second PI poll longer, and the last scan stays outside its projection.
    return dict(pipe=1, deferred=deferred, drain=132, end=135, bands=[
        dict(prep=1, issue=3, post=4, first=5, last=35, idle=40, join=42,
             enter=49, leave=67, release=68,
             scan=dict(lo=103, hi=110) if deferred else dict(lo=69, hi=76)),
        dict(prep=43, issue=45, post=46, first=47, last=95, idle=98, join=99,
             enter=100, leave=120, release=121, scan=dict(lo=123, hi=130)),
    ])


class TestAccounting(unittest.TestCase):
    def test_projection_transport(self):
        import sys
        from pathlib import Path
        guest = Path(__file__).resolve().parents[1] / "tinybrain_staged_native"
        with patch.object(sys, "path", [str(guest), *sys.path]):
            from test_projection_receipt import sample, validate
            fixture = validate(sample(True), all_roles=True)
        with patch.object(score, "capture", return_value={"result": fixture}):
            m = score.staged_trace("staged-mixed-all")["metrics"]
        media = (768*28672 + 307*65536 + 45568 + 336*28672 + 48*52224
                 + 288*(18944+27136))
        self.assertEqual(m["step_packed_media_bytes"], media)
        self.assertEqual(m["step_packed_valid_bytes"], media-5120-(768+336+288)*256)
        self.assertEqual(m["step_shared_packet_reads_avoided"], 0)

    def test_nested_reader_reconciles_once(self):
        op = dict(wall=200, reader=150, rail=100, copy=40, sd=60, pi=30,
                  reads=1, chunks=2, sectors=145)
        phase = dict(ticks=400, operators=dict(head=op, down=op), rail=dict(sd=120,pi=60,cache=20))
        m = score.operator_costs(phase)
        self.assertEqual(m["head_outside_s"],50/score.HZ)
        self.assertEqual(m["outside_s"],100/score.HZ)
        self.assertEqual(m["copy_s"],80/score.HZ)
        self.assertEqual(m["adapter_s"],20/score.HZ)
        self.assertEqual(m["down_controls_s"],10/score.HZ)
        with self.assertRaisesRegex(ValueError, "close"):
            score.operator_costs(dict(phase, ticks=399))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            score.operator_costs(dict(phase, operators=dict(head=dict(op, copy=51))))

    def test_mixed_packed_only_comparison(self):
        def capture(name):
            direct = name == "staged-mixed-direct"
            p = dict(ticks=100, calls=18, sectors=900, bytes=1000 if direct else 459752,
                     direct_bytes=458752 if direct else 0, direct_calls=16 if direct else 0,
                     rail=dict(sd=20, pi=11 if direct else 10),
                     mix=dict(wb=0 if direct else 9, packets=16, projects=32,
                              exec=1, drains=1, batches=1))
            ids = dict(prefill=7, input=7, next=11, setup=2, finish=3, total=305)
            return dict(result=dict(ids=ids, phases=[p]*3))
        with patch.object(score, "capture", side_effect=capture):
            m = score.compare_native(mixed=True)["metrics"]
        self.assertEqual(m["step_copy_bytes_removed"], 458752)
        self.assertEqual(m["step_wall_saved_s"], 0)
        self.assertEqual(m["step_packet_wb_saved_s"], 9/score.HZ)
        self.assertEqual(m["step_other_saved_s"], -8/score.HZ)
        changed = capture("staged-mixed-direct")
        changed["result"]["phases"][0]["mix"]["projects"] += 1
        with patch.object(score, "capture", side_effect=[changed, capture("staged-mixed")]):
            with self.assertRaisesRegex(ValueError, "traffic"):
                score.compare_native(mixed=True)

    def test_mixed_writeback_separate_from_dma_and_compute(self):
        p = dict(ticks=100, calls=18, sectors=900, bytes=896*512+1000,
                 rail=dict(select=1, sd=20, cache=3, arm=4, pi=10, join=5, restore=6),
                 mix=dict(wb=11, packets=16, projects=32, exec=1, drains=1, batches=1))
        ids = dict(prefill=7, input=7, next=11, setup=2, finish=3, total=305)
        with patch.object(score,"capture",return_value=dict(result=dict(ids=ids, phases=[p]*3))):
            s = score.staged_native("staged-mixed")
        self.assertEqual(s["arms"][1]["other"],40)
        self.assertEqual(s["metrics"]["step_shared_packet_reads_avoided"],16)
        self.assertEqual(s["metrics"]["step_native_media_bytes"],2048)
        self.assertEqual(s["metrics"]["step_packed_valid_bytes"],454656)

    def test_native_matching(self):
        def capture(name):
            direct = name == "staged-direct"
            phase = dict(ticks=100 if direct else 110, calls=2, sectors=2,
                         bytes=501 if direct else 1013, direct_bytes=512 if direct else 0,
                         rail=dict(select=1, sd=20, cache=3, arm=4, pi=11 if direct else 10,
                                   join=5, restore=6))
            ids = dict(prefill=7, input=7, next=11, setup=2, finish=3, total=3*phase["ticks"]+5)
            return dict(result=dict(ids=ids, phases=[phase]*3))
        with patch.object(score, "capture", side_effect=capture):
            m = score.compare_native()["metrics"]
        self.assertEqual(m["step_copy_bytes_removed"], 512)
        self.assertEqual(m["step_wall_saved_s"], 10/score.HZ)
        self.assertEqual(m["step_pi_saved_s"], -1/score.HZ)
        self.assertEqual(m["step_other_saved_s"], 11/score.HZ)
        whole = capture("staged-direct")
        whole["result"]["phases"][0]["calls"] = 1
        with patch.object(score, "capture", side_effect=[whole, capture("staged-direct")]):
            m = score.compare_native(whole=True)["metrics"]
        self.assertEqual(m["step_transactions_removed"],1)
        self.assertEqual(m["step_copy_bytes_removed"],0)
        bad = capture("staged-direct")
        bad["result"]["phases"][2]["sectors"] += 1
        with patch.object(score, "capture", side_effect=[bad, capture("staged-native")]):
            with self.assertRaisesRegex(ValueError, "traffic"):
                score.compare_native()

    def test_native_long_prefill(self):
        rail = dict(select=1, sd=20, cache=3, arm=4, pi=10, join=5, restore=6)
        phases = [dict(ticks=n, calls=1, sectors=2, bytes=1010, rail=rail)
                  for n in (100, (1<<32)+200, 300)]
        ids = dict(prefill=7, input=7, next=11, setup=2, finish=3, total=(1<<32)+605)
        with patch.object(score, "capture", return_value=dict(result=dict(ids=ids, phases=phases))):
            s = score.staged_native()
        self.assertEqual(s["arms"][1]["other"], (1<<32)+151)
        m = s["metrics"]
        self.assertEqual((m["step_sd_bytes"], m["step_pi_bytes"], m["step_sector_excess_bytes"]),
                         (1024, 1024, 14))
        self.assertEqual(m["step_output"], 11)
        self.assertEqual(m["step_pi_observed_MBps"], 4800)
        self.assertAlmostEqual(m["total_s"], sum(p["ticks"] for p in phases)/score.HZ + 5/score.HZ)
        for p in phases:
            p.update(direct_calls=1, direct_bytes=512, bytes=498, calls=2)
        with patch.object(score, "capture", return_value=dict(result=dict(ids=ids, phases=phases))):
            d = score.staged_native("staged-direct")["metrics"]
        self.assertEqual(d["step_sector_excess_bytes"], 14)
        self.assertEqual(d["step_direct_bytes"] + d["step_copy_bytes"], m["step_copy_bytes"])

    def test_pair_residual_and_cold_fill(self):
        def pi(t):
            return dict(enter=t, issue=t+1, post=t+2, last=t+5, idle=t+6,
                        join=t+7, boot=t+8, before=t+9, project=t+19)
        def sd(post, observe, end):
            return dict(publish=post-1, posted=post, observe=observe, head=end, reads=2, raw=0x8000)
        row = dict(run=dict(start=10, cache=11, arm=12, drain=83, stop=85, settled=98, checked=110),
                   gate=dict(sd=sd(15,16,30), pi=pi(33)), up=dict(sd=sd(32,53,60), pi=pi(61)))
        a = score.pair_arm(row, 8)
        self.assertEqual((a["up_head_wait"], a["up_head_age"], a["turn"]), (7,28,28))
        self.assertEqual((a["priced"], a["post_through_use"], a["wall"]), (65,68,73))
        self.assertEqual((a["inclusive"], a["cycle"]), (100,102))

    def test_head_delay_is_not_exposed_wait(self):
        r = dict(start=10, cache=14, arm=16, publish=19, posted=20, enter=21,
                 issue=23, post=24, last=55, idle=60, join=61, boot=64)
        u = dict(observe=84, head=89, before=65, project=80, drain=83, end=90,
                 stop=95, settled=108, checked=115)
        row = dict(run=r, use=u, bus=dict(first=0x88008001, reads=4))
        a = score.list_arm(row, 1)
        self.assertEqual((a["list_to_head"], a["head_wait"], a["wall"]), (69, 5, 80))
        self.assertEqual((a["cycle"], a["inclusive"], a["gaps"]), (114,105,4))

    def test_staged_observations_are_nested(self):
        r = dict(sd=dict(setup=20, init=25, config=30, select=31, ready=46, cache=50),
                 pi=dict(issue=57, post=60, first=63, last=80, idle=85, join=87, polls=5),
                 use=dict(restore=90, release=95, check=108, project=130, drain=135, verify=150))
        with patch.object(score, "capture", return_value=dict(result=r)):
            s = score.staged_gate()
        self.assertEqual(sum(s["arms"][0]["phases"].values()), 150)
        m = s["metrics"]
        self.assertEqual((m["sd_read"], m["sd_select_read"], m["sd_pi"]), (15, 16, 43))
        self.assertEqual((m["pi_busy_lower"], m["pi_issue_idle"]), (20, 28))
        self.assertLess(m["pi_MBps_low"], m["pi_MBps_high"])

    def test_router_switch_does_not_add_nested_phases(self):
        run = dict(route=29,project=51,end=54,sp=dict(prep=7,wait=11))
        arm = score.router_arm(run)
        self.assertEqual(sum(arm["foreground"].values()),54)
        self.assertEqual(arm["stats"]["project"],22)
        self.assertEqual(arm["stats"]["router_wait"],11)
        with self.assertRaises(ValueError):
            score.router_arm(dict(run,route=17))

    def test_direct_no_copy_still_charges_ready_interval(self):
        run = dict(prepare=4,bind=9,checks=128,end=60,direct=1,
                   ops=[dict(copy=17,ready=19,enter=28,leave=45,release=47)],
                   drains=[dict(begin=48,halt=53,down=55)])
        arm = score.bound_arm(run)
        self.assertEqual(sum(arm["foreground"].values()),60)
        self.assertEqual(arm["stats"]["acquire"],2)
        self.assertEqual(arm["stats"]["copy_bytes"],0)

    def test_live_bind_charges_copy_with_no_payload_pi(self):
        run = dict(prepare=4,bind=9,checks=128,end=60,
                   ops=[dict(copy=17,ready=27,enter=28,leave=45,release=47)],
                   drains=[dict(begin=48,halt=53,down=55)])
        arm = score.bound_arm(run)
        self.assertEqual(sum(arm["foreground"].values()),60)
        self.assertEqual(arm["stats"]["execute"],51)
        self.assertEqual(arm["stats"]["without_copy"],50)
        self.assertEqual(arm["stats"]["copy_bytes"],28672)
        self.assertEqual(arm["stats"]["pi_bytes"],0)

    def test_landing_poll_excludes_preceding_use_even_when_idle_is_observed_late(self):
        bands = []
        for j in range(16):
            t = 10+j*100
            p = dict(n=28416,lookup=t,prep=t+2,issue=t+6,post=t+7,first=t+8,
                     resume=t+75 if j else t+9,last=t+89,idle=t+90,join=t+92)
            bands.append(dict(pi=p,a=t+110,b=t+120,c=t+122,d=t+142,release=t+145,
                              begin=t+150 if j%2 else 0,end=t+160 if j%2 else 0))
        run = dict(early=1,selective=1,bands=bands,one=3,ready=6,drain=1675,end=1680)
        arm = score.landing_arm(run)
        self.assertEqual(sum(arm["foreground"].values()),1680)
        self.assertEqual(arm["stats"]["poll"],81+15*15)
        self.assertEqual(arm["stats"]["lines"],2*1776+14*48)
        self.assertEqual(arm["stats"]["overlap_low"],15*30+7*10)
        self.assertEqual(arm["stats"]["busy_on_return"],16)
        bands[2]["pi"]["last"] = 217
        arm = score.landing_arm(run)
        self.assertEqual(arm["bounds"][2]["overlap_low"],0)
        self.assertEqual(arm["bounds"][2]["overlap_high"],40)
        self.assertEqual(arm["stats"]["busy_on_return"],15)

    def test_gate_orders(self):
        calls = []
        for j in range(32):
            t = 10+50*j
            pi = dict(j=j,n=28672,prep=t,issue=t+4,post=t+5,
                      first=t+7,last=t+13,idle=t+15,join=t+17)
            calls.append(dict(pi=pi,enter=t+18,leave=t+28+j//16,release=t+34))
        run = dict(one=4,ready=8,begin=795,finish=803,drain=1610,end=1613,
                   calls=calls,selective=0)
        arm = score.fanout_arm(dict(run,position_major=True))
        self.assertEqual([r["j"] for r in arm["up_entries"]],[8,24])
        self.assertEqual(arm["stats"]["first_project"],160)
        self.assertEqual(arm["stats"]["second_project"],176)
        self.assertEqual(arm["stats"]["writer"],0)
        self.assertEqual(arm["stats"]["all_drain"],11)
        self.assertEqual(arm["stats"]["first_up_through_release"],34)
        for c in calls[1::2]:
            c["pi"] = None
        run.update(begin=0,finish=0)
        arm = score.fanout_arm(dict(run,position_major=False))
        self.assertEqual(arm["stats"]["first_project"],168)
        self.assertEqual(arm["stats"]["all_drain"],3)
        self.assertEqual(arm["stats"]["first_up_through_release"],84)
        for paired,gap in ((False,800),(True,100)):
            arm = score.fanout_arm(dict(run,paired=paired))
            self.assertEqual(arm["stats"]["issue_gap_mean"],gap)
            self.assertEqual(arm["stats"]["release_gap_mean"],gap-66)
            self.assertEqual(len(arm["pairs"]),8)
            self.assertEqual(sum(arm["foreground"].values()),1613)
        for early in (True,False):
            folds = ([dict(row=64*i,n=64,begin=195+i*200,end=201+i*200) for i in range(8)]
                     if early else [dict(row=0,n=512,begin=1615,end=1663)])
            arm = score.fanout_arm(dict(run,paired=True,drained=1613,
                                        end=1614 if early else 1665,folds=folds))
            self.assertEqual(arm["stats"]["gate_live_bytes"],512 if early else 4096)
            self.assertEqual(arm["foreground"]["drain"],3)
            self.assertEqual(arm["foreground"]["activation"],48)
            self.assertEqual(sum(arm["foreground"].values()),arm["wall"])

    def test_shared_gate_releases_both_and_reacquires_after_writer(self):
        calls = []
        for j in range(32):
            t = 10+40*j+(50 if j>=16 else 0)
            pi = None if j%2 else dict(j=j,n=28416,prep=t,issue=t+4,post=t+5,
                                       first=t+7,last=t+13,idle=t+15,join=t+17)
            calls.append(dict(pi=pi,enter=t+18,leave=t+33,release=t+34))
        run = dict(one=4,ready=8,begin=650,finish=700,drain=1340,end=1343,
                   calls=calls,selective=1)
        arm = score.fanout_arm(run)
        self.assertEqual(sum(arm["foreground"].values()),1343)
        self.assertEqual(arm["addressed_lines"],([1776]+[48]*7)*2)
        self.assertEqual(arm["stats"]["lines"],4224)
        self.assertEqual(arm["stats"]["writer"],50)
        self.assertEqual(arm["stats"]["first_up_join"],17)
        self.assertEqual(arm["stats"]["first_up_through_release"],74)
        self.assertEqual(arm["stats"]["second_project"],240)
        self.assertEqual(arm["stats"]["pi_bytes"],454656)
        # The same call sequence inside a charged profile window must
        # count the two readbacks and the gap through close exactly once.
        arm = score.fanout_arm(dict(run,window=dict(arm=17,restore=19,total=1382)))
        self.assertEqual(arm["wall"],1382)
        self.assertEqual(sum(arm["foreground"].values()),1382)
        self.assertEqual(arm["stats"]["boundary"],3)
        self.assertEqual(arm["stats"]["first_up_join"],17)

    def test_sync_head_single_lease_paid_preparation_and_tail(self):
        runs = []
        for compact in (0,1,1,0):
            bands = []
            for i in range(8):
                t = 10+100*i
                n = (45360 if compact else 45568) if i==7 else 65536-16*compact
                bands.append(dict(n=n,prep=t,issue=t+5,post=t+6,first=t+7,
                                  last=t+44,idle=t+48,join=t+49,enter=t+50,
                                  leave=t+90,release=t+94))
            runs.append(dict(pipe=0,ready=8,drain=810,end=820,bands=bands))
        with patch.object(score, "capture", return_value={"result":{"runs":runs}}):
            result = score.synchronous("sync-head")
        m = result["metrics"]
        self.assertEqual((m["saved_bytes"],m["saved_lines"],m["saved_tail_n"]), (320,20,208))
        self.assertEqual((m["padded_prepare"],m["padded_other"],m["saved_wall"]), (8,58,0))
        self.assertEqual((m["saved_pi_low"],m["saved_pi_high"]), (-40,40))
        self.assertEqual(sum(result["arms"][0]["foreground"].values()),820)

    def test_expert_acquires_both_and_reuses_incoming_geometry(self):
        for size, trailers in ((18944,32),(26880,16)):
            bands = [dict(n=size if 16<=i<28 else 28416, prep=5, issue=8)
                     for i in range(29)]
            for selective in (0,1):
                arm = dict(foreground=dict(cache=87))
                score.cache_events(arm,dict(bands=bands,selective=selective))
                self.assertEqual([len(v) for v in arm["cache_events"].values()],[2,15,12])
                expected = 2*1776+15*48+12*trailers if selective else (17*28416+12*size)//16
                self.assertEqual(arm["lines"],expected)

    def test_expert_first_down_observation_gap(self):
        bands = []
        for i in range(29):
            t = i*100
            bands.append(dict(n=28416, prep=t, issue=t+3, post=t+4, first=t+5,
                              last=t+85, idle=t+90, join=t+92, enter=t+106,
                              leave=t+118, release=t+120))
        # PI returns while the CPU may be preparing down. Only the initial
        # busy observation and a late idle observation are available.
        bands[16]["last"] = 1604
        run = dict(bands=bands, pipe=1, drain=2921, end=2925,
                   cpu=dict(begin=6,ready=70,act=1621,done=1670,down=1688))
        arm = score.account(run)
        score.expert_events(arm,run)
        self.assertEqual(arm["waits"][0]["blocked"],20)
        down = arm["stages"]["down_first"]
        self.assertEqual((down["exposed"],down["lower"],down["upper"]),(2,0,87))
        self.assertEqual(arm["stages"]["other_28"]["lower"],28*81)
        self.assertEqual(arm["foreground"]["gather_swiglu"],49)
        self.assertEqual(sum(arm["foreground"].values()),2925)

    def test_attention_softmax_nested_and_dma_geometry(self):
        runs = [dict(n=n, rsp=rsp, append=11, attend=100-30*rsp, sm=50,
                     drain=2, total=113-30*rsp, peak=0, diff=0)
                for n in (24, 128) for rsp in (0, 1, 1, 0)]
        with patch.object(score, "capture", return_value={"result": {"runs": runs}}):
            result = score.attention()
            runs[0]["total"] += 50
            with self.assertRaises(ValueError):
                score.attention()
        for n, count, size in ((24, 60, 18624), (128, 112, 79360)):
            layout = result["static_rsp"][n]
            self.assertEqual((layout["data_dmas"],layout["data_bytes"]), (count,size))
            self.assertEqual(result["metrics"][f"live{n}_saved_total"], 30)
            self.assertEqual(result["metrics"][f"live{n}_saved_sm"], 0)

    def test_serial_and_deferred_conserve_wall(self):
        serial, early = [score.scan_arm(example(x)) for x in (False, True)]
        for arm in (serial, early):
            m = arm["foreground"]
            self.assertEqual(sum(m.values()), 135)
            self.assertEqual(m["scan_prior"], 7)
            self.assertEqual(m["scan_final"], 7)
            self.assertEqual(m["poll"], sum(w["blocked"] for w in arm["waits"]))
        self.assertEqual(early["follow_poll"]-serial["follow_poll"], 8)
        self.assertEqual(serial["foreground"]["project"]-early["foreground"]["project"], 7)
        self.assertEqual(serial["project_inclusive"], early["project_inclusive"])
        self.assertEqual(serial["prior_outside_project"], 7)
        self.assertEqual(early["prior_outside_project"], 0)

    def test_gate_reissue_gap_includes_work_once(self):
        runs = []
        for mode in (0, 1, 2, 3, 3, 2, 1, 0):
            first = dict(issue=5, post=6, first=7, last=40, idle=42, join=43,
                         enter=44, leave=55, release=56)
            second = dict(issue=44, post=45, first=46, last=79, idle=80, join=81,
                          enter=82, leave=93, release=94)
            if mode == 1:
                first.update(enter=82, leave=88, release=89)
                second.update(enter=90)
            elif mode == 2:
                second.update(issue=57, post=58, first=59)
            elif mode == 3:
                first.update(enter=47)
            runs.append(dict(mode=mode, parts=[first, second] if mode else [first],
                             prep=1, ready=4, drain=95 if mode else 57, end=97 if mode else 59))
        with patch.object(score, "capture", return_value={"result": {"runs": runs}}):
            m = score.gate()["metrics"]
        self.assertEqual(m["serial_join_to_reissue"], 14)
        self.assertEqual(m["early_join_to_reissue"], 1)
        self.assertEqual(m["early_poll"], 35+24)
        self.assertEqual(m["early_busy_after_gate"], 1)
        self.assertEqual(m["serial_minus_early_wall"], 0)


if __name__ == "__main__":
    unittest.main()
