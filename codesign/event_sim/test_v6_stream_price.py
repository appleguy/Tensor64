"""Synthetic partitions plus rejection paths for the stream panels."""
import unittest
from .v6_stream_price import bank_panel,deltas,score,prefill_pair,signed_pi


def synthetic():
    cases=[]
    for name,arms in (("gate4","sddsdssd"),("dn4","sddsdssd"),("dn6","ssss")):
        for j,arm in enumerate(arms):
            i=len(cases)
            body = (10 if arm=="s" else 6) + (15 if j==0 else 0)
            start = 2**32-2
            cases.append(dict(id=i,shape=name,arm=arm,warm=int(j==0),prime=2,body=body,
                              tail=2,wall=4+body,tiles=8,launches=8,acts=1,
                              stamp=dict(id=i,start=start,prime_end=0,tail_start=body,end=body+2),
                              out=8,**{"in":32}))
    return dict(cases=cases,terminal="V6S,END,cases=20,errors=0",
                preparation=dict(gate4={},dn4={},dn6={}),dmem={})


class Stream(unittest.TestCase):
    def test_signed_sd_observed_and_unobserved_service(self):
        from scripts.test_q8_capture import runner
        from scripts.test_v6_head_sd_log import receipt
        from .v6_stream_price import head_sd_panel,PINS
        target="v6-head-sd"
        self.assertEqual(PINS[target],runner.IMAGES[target][1])
        def panel(physical=True):
            return runner.logs.verify(target,("\n".join(receipt(physical))+"\n").encode())
        r=panel()
        measured=head_sd_panel(r)
        self.assertEqual(measured["metrics"]["first_complete"],3)
        self.assertEqual(measured["metrics"]["observed_jobs"],32)
        self.assertEqual(measured["metrics"]["sd_bytes"],1818624)
        self.assertEqual([p["ids"] for p in measured["details"]["pairs"]],[[1,0],[2,3],[4,5],[7,6]])
        self.assertGreater(measured["cases"][1]["late"],0)
        self.assertEqual(measured["cases"][2]["late"],0)
        self.assertEqual(measured["metrics"]["added_late"],0)
        self.assertEqual(measured["metrics"]["added_total"],0)
        with self.assertRaises(ValueError):
            head_sd_panel(panel(False))
        for k in ("final_head","end_to_observed","stage"):
            r=panel()
            r["cases"][1]["sd"][k]-=1
            with self.assertRaises(ValueError):
                head_sd_panel(r)

    def test_hint_landing_preserves_pi_censoring_and_stage_wall(self):
        from scripts.test_v6_hint_landing import TARGET,receipt,runner
        from .v6_stream_price import hint_landing,PINS
        self.assertEqual(PINS[TARGET],runner.IMAGES[TARGET][1])
        r=runner.logs.verify(TARGET,receipt())
        price=hint_landing(r)
        for shape in "vuq":
            clock=price["clocks"][shape]
            self.assertEqual(sum(clock["parts"].values()),clock["wall"])
            self.assertEqual(price["metrics"][shape+"_first_busy"],1)
            self.assertEqual(price["details"][shape]["observations"][2]["pi_lower"],0)
            self.assertEqual(price["metrics"][shape+"_saved"],30)
        r["cases"][3]["act"]+=1
        with self.assertRaises(ValueError):
            hint_landing(r)

    def test_activation_order_keeps_only_matched_steady_ports(self):
        from scripts.test_v6_activation_carry import TARGET,receipt,runner
        from .v6_stream_price import activation_panel,PINS
        self.assertEqual(PINS[TARGET],runner.IMAGES[TARGET][1])
        rows=runner.logs.verify(TARGET,receipt())
        obs=activation_panel(rows)
        self.assertEqual(obs["clocks"]["dn4"]["carry"],dict(to_len=40,lead=70,active=600,join=35))
        self.assertEqual(obs["clocks"]["dn6"]["cautious"],dict(to_len=50,lead=80,active=600,join=95))
        self.assertEqual([x["ids"] for x in obs["details"]["dn6"]["pairs"] if x["included"]],
                         [[11,10],[12,13],[15,14]])
        rows["cases"][12]["bytes"]=18944
        with self.assertRaises(ValueError):
            activation_panel(rows)
        with self.assertRaises(ValueError):
            activation_panel(runner.logs.verify(TARGET,receipt(False)))

    def test_v6vt_prices_one_layout_and_separates_setup(self):
        from scripts.test_v6_value_q8 import runner,receipt
        from .v6_stream_price import value_multi_panel,PINS
        self.assertEqual(PINS["v6-value-prompt"],runner.IMAGES["v6-value-prompt"][1])
        rows=runner.logs.verify("v6-value-prompt",receipt(variant="V6VT"))
        obs=value_multi_panel(rows,prompt=True)
        self.assertEqual(obs["metrics"]["logits"],1536)
        self.assertEqual([obs["clocks"][x]["rows"] for x in "tbms"],[1,1,2,2])
        self.assertEqual(obs["clocks"]["s"]["active"],450000)
        self.assertEqual(obs["metrics"]["m_setup_cache"],600)
        self.assertEqual([d["ids"] for d in obs["details"]["paired_a"]["pairs"]],[[6,7],[9,8]])
        self.assertEqual([d["ids"] for d in obs["details"]["single_i"]["pairs"]],[[0,1],[15,14]])
        rows["cases"][7]["setup"]["profile"]+=1
        with self.assertRaises(ValueError):
            value_multi_panel(rows,prompt=True)

    def test_exact32_idle_brackets_do_not_duplicate_active_measurements(self):
        from scripts.test_v6_value_q8 import runner,receipt
        from .v6_stream_price import value_multi_panel,PINS
        mode="v6-value-exact32"
        self.assertEqual(PINS[mode],runner.IMAGES[mode][1])
        rows=runner.logs.verify(mode,receipt(variant="V6X32"))
        obs=value_multi_panel(rows,exact32=True)
        self.assertEqual(obs["metrics"]["logits"],768)
        self.assertEqual(set(obs["clocks"]),set("bs"))
        pairs=lambda tag:[p["ids"] for p in obs["details"][tag]["pairs"]]
        self.assertEqual(pairs("scheduled_i"),[[0,1],[3,2],[8,9],[11,10]])
        self.assertEqual(pairs("scheduled_a"),[[4,5],[7,6]])
        self.assertEqual(pairs("b_active_minus_before"),[[4,0],[7,3]])
        self.assertEqual(pairs("b_active_minus_after"),[[4,8],[7,11]])
        for clock in obs["clocks"].values():
            self.assertEqual(clock["work_delta"],clock["active"]-clock["idle"])
        rows["cases"][6]["impl"]="b"
        with self.assertRaises(ValueError):
            value_multi_panel(rows,exact32=True)

    def test_v6vb_three_layouts_on_one_vector(self):
        from scripts.test_v6_value_q8 import runner,receipt
        from .v6_stream_price import value_multi_panel,PINS
        mode="v6-value-block"
        self.assertEqual(PINS[mode],runner.IMAGES[mode][1])
        rows=runner.logs.verify(mode,receipt(variant="V6VB"))
        obs=value_multi_panel(rows,block=True)
        self.assertEqual(obs["metrics"]["logits"],768)
        self.assertEqual(set(obs["clocks"]),set("cpb"))
        self.assertTrue(all(c["rows"]==1 for c in obs["clocks"].values()))
        self.assertEqual([d["ids"] for d in obs["details"]["stripe_a"]["pairs"]],[[3,5],[8,6]])
        self.assertEqual([d["ids"] for d in obs["details"]["traversal_i"]["pairs"]],[[1,2],[10,9]])
        rows["cases"][5]["check"]["logits"]=128
        with self.assertRaises(ValueError):
            value_multi_panel(rows,block=True)

    def test_v6y_spaced_is_one_input(self):
        from scripts.test_v6_value_q8 import runner,receipt
        from .v6_stream_price import value_multi_panel,PINS
        mode="v6-value-ordered"
        self.assertEqual(PINS[mode],runner.IMAGES[mode][1])
        rows=runner.logs.verify(mode,receipt(variant="V6Y"))
        obs=value_multi_panel(rows,ordered=True)
        self.assertEqual(obs["metrics"]["logits"],1024)
        self.assertEqual(obs["clocks"]["s"]["rows"],1)
        self.assertEqual([d["ids"] for d in obs["details"]["signed_a"]["pairs"]],[[4,7],[11,8]])
        self.assertEqual([d["ids"] for d in obs["details"]["spaced_i"]["pairs"]],[[0,2],[15,13]])
        rows["cases"][13]["check"]["logits"]=128
        with self.assertRaises(ValueError):
            value_multi_panel(rows,ordered=True)

    def test_v6u_counts_no_second_pi_or_setup(self):
        from scripts.test_v6_value_q8 import runner,receipt
        from .v6_stream_price import value_multi_panel
        rows=runner.logs.verify("v6-value-multi",receipt(variant="V6U"))
        obs=value_multi_panel(rows)
        self.assertEqual(obs["metrics"]["logits"],1536)
        self.assertEqual(obs["clocks"]["m"]["rows"],2)
        self.assertEqual(obs["clocks"]["m"]["idle"],450000)
        self.assertEqual([d["ids"] for d in obs["details"]["prefill_a"]["pairs"]],[[10,11],[13,12]])
        rows["cases"][15]["stamp"]["work_end"]-=1
        with self.assertRaises(ValueError):
            value_multi_panel(rows)

    def test_v6z_mirror_and_no_pair_credit(self):
        from scripts.test_v6_value_q8 import runner,receipt
        from .v6_stream_price import value_multi_panel,PINS
        mode="v6-value-decode"
        self.assertEqual(PINS[mode],runner.IMAGES[mode][1])
        rows=runner.logs.verify(mode,receipt(variant="V6Z"))
        obs=value_multi_panel(rows,decode=True)
        self.assertEqual(obs["metrics"]["logits"],768)
        self.assertEqual(set(obs["clocks"]),set("tch"))
        self.assertTrue(all(c["rows"]==1 for c in obs["clocks"].values()))
        self.assertEqual([d["ids"] for d in obs["details"]["compiler_a"]["pairs"]],[[3,4],[8,7]])
        self.assertEqual([d["ids"] for d in obs["details"]["assembly_i"]["pairs"]],[[0,2],[11,9]])
        with self.assertRaises(ValueError):
            value_multi_panel(rows)
        rows["cases"][10]["check"]["logits"]=128
        with self.assertRaises(ValueError):
            value_multi_panel(rows,decode=True)

    def test_haidass_placement_steady_samples(self):
        from scripts.test_haidass_acc_active_log import ROW_TARGET,receipt,runner
        from .v6_stream_price import haidass_active
        rows=runner.logs.verify(ROW_TARGET,receipt(row=True))
        panel=haidass_active(rows,placement=True)
        self.assertEqual(panel["metrics"]["words"],17920)
        self.assertEqual(panel["metrics"]["b_observations_pi_busy"],0)
        self.assertEqual(panel["cases"][6]["tail"],0)
        self.assertEqual([p["ids"] for p in panel["paired"]["AB"]["pairs"]],
                         [[5,6],[8,11],[14,13],[19,16]])
        rows["plan"]["pi_bytes"]=57792
        with self.assertRaises(ValueError):
            haidass_active(rows,placement=True)

    def test_panel_reuse_charges_conversion_once(self):
        from .v6_stream_price import haidass_active
        from scripts.test_haidass_acc_active_log import PANEL_TARGET,receipt,runner
        rows=runner.logs.verify(PANEL_TARGET,receipt(panel=True))
        result=haidass_active(rows,placement=True,panels=True)
        pairs=result["paired"]["AD"]["pairs"]
        self.assertEqual(result["metrics"]["words"],35840)
        self.assertEqual(len(pairs),4)
        self.assertTrue(all(x["requests"]==217 for x in pairs))
        self.assertTrue(all(x["charged"]==x["wall"]+x["reformat"]+x["transition"]
                            for x in pairs))
        self.assertEqual(result["metrics"]["AD_reuse1_count"],result["paired"]["AD"]["median"]["charged"])
        from statistics import median
        self.assertEqual(result["metrics"]["AD_reuse6_count"],median(x["charged"]+5*x["wall"] for x in pairs))
        rows["cases"][2]["pack"]["charged"]+=1
        with self.assertRaises(ValueError):
            haidass_active(rows,placement=True,panels=True)

    def test_haidass_active(self):
        from scripts.test_haidass_acc_active_log import TARGET,receipt,runner
        from .v6_stream_price import haidass_active
        rows=runner.logs.verify(TARGET,receipt())
        panel=haidass_active(rows)
        self.assertEqual([p["ids"] for p in panel["paired"]["AB"]["pairs"]],
                         [[5,6],[8,11],[14,13],[19,16]])
        for c in panel["cases"]:
            self.assertEqual(c["start_to_sp"]+c["total"]+c["tail"]+c["after_join"],c["wall"])
            self.assertEqual(max(c["pi"],c["sp_done"]),c["join_end"])
        rows["cases"][7]["stamp"]["sp1"]+=1
        with self.assertRaises(ValueError):
            haidass_active(rows)
        with self.assertRaises(ValueError):
            haidass_active(runner.logs.verify(TARGET,receipt(False)))

    def test_folded_hint(self):
        from scripts.test_v6_router_hint_log import TARGET,runner,receipt
        from .v6_stream_price import folded_hint
        rows=runner.logs.verify(TARGET,receipt())
        self.assertEqual(folded_hint(rows)["metrics"]["resident_11_bytes"],203808)
        rows["cases"][3]["work"]+=1
        with self.assertRaises(ValueError):
            folded_hint(rows)

    def test_aligned_router(self):
        from scripts.test_v6_early_router_log import LAYOUT,runner,receipt
        from .v6_stream_price import early_router_panel
        obs=runner.logs.verify(LAYOUT,receipt(True))
        data=early_router_panel(obs,layout=True)
        self.assertEqual([p["ids"] for p in data["paired"]["regular"]["ae"]["pairs"]],
                         [[0,2],[11,9],[12,14],[23,21]])
        self.assertEqual(data["metrics"]["regular_bp_saved"],0)
        obs["cases"][16]["k"]=8
        with self.assertRaises(ValueError):
            early_router_panel(obs,layout=True)

    def test_cold_early_router(self):
        from scripts.test_v6_early_router_log import runner,receipt,TARGET
        from .v6_stream_price import early_router_panel
        obs=runner.logs.verify(TARGET,receipt())
        data=early_router_panel(obs)
        self.assertEqual(data["paired"]["regular"]["pairs"][0]["ids"],[0,1])
        self.assertTrue(all(r["included"] for r in data["paired"]["ties"]["pairs"]))
        obs["cases"][7]["prob"]=1
        with self.assertRaises(ValueError):
            early_router_panel(obs)

    def test_haidass_family(self):
        from scripts.test_haidass_acc_family_log import TARGET,receipt,runner
        from .v6_stream_price import haidass_family
        rows=runner.logs.verify(TARGET,receipt())
        panel=haidass_family(rows)
        self.assertEqual(panel["metrics"]["words"],19200)
        for i,s in enumerate("wml"):
            pairs=panel["paired"][s]["pairs"]
            self.assertEqual([x["included"] for x in pairs],[False,True,True,True,True])
            self.assertEqual(pairs[-1]["ids"],[10*i+8,10*i+9])
        rows["cases"][13]["io"]["pi0"]|=1
        with self.assertRaises(ValueError):
            haidass_family(rows)

    def test_haidass_acc(self):
        from scripts.test_haidass_acc_log import TARGET,receipt,runner
        from .v6_stream_price import haidass_panel
        rows=runner.logs.verify(TARGET,receipt())
        h=haidass_panel(rows)
        self.assertEqual([x["ids"] for x in h["paired"]["pairs"] if x["included"]],
                         [[2,3],[5,4],[7,6],[8,9]])
        self.assertEqual(h["clocks"]["b"]["total"],32132)
        self.assertEqual(h["metrics"]["words"],2560)
        rows["cases"][6]["stamp"]["sp0"]-=1
        with self.assertRaises(ValueError):
            haidass_panel(rows)
        with self.assertRaises(ValueError):
            haidass_panel(runner.logs.verify(TARGET,receipt(False)))

    def test_real_next_band_order_and_tail(self):
        from scripts.test_v6_head_signed_stream import receipt,runner,TARGET
        from .v6_stream_price import signed_stream
        r=runner.logs.verify(TARGET,receipt())
        p=signed_stream(r)
        self.assertEqual([v["ids"] for v in p["paired"]["pairs"]],[[0,1],[3,2],[5,4],[6,7]])
        self.assertEqual(p["metrics"]["logits"],13456)
        self.assertEqual([x["impl"] for x in p["details"]["t"]["cases"]],["d","d"])
        from .v6_tied import project
        from .v6_stream_price import PINS
        from .v6_signed_readout import replace_turn
        from .v6_resource_trace import validate
        setup=dict(rom_zhash=PINS["v6-head-dual"],evidence="MEASURED-PHYS",init=dict(setup=500))
        # Synthetic receipt from the shared runner tests, never persisted as evidence.
        panel=dict(p,rom_zhash=PINS[TARGET],evidence="MEASURED-PHYS")
        for vocab,tail in ((32000,72),(16384,56)):
            dual=project(panel,"dual",vocab,emit=True,setup_panel=setup)
            strip=project(panel,"strips",vocab,emit=True,setup_panel=setup)
            self.assertEqual(strip["stats"]["tail"],tail)
            self.assertEqual(strip["count"]-dual["count"],230)
            self.assertEqual(strip["terms"]["image"],730)
            self.assertEqual(strip["stats"]["pi_bytes"],630*vocab)
            self.assertEqual(strip["stats"]["tail_sp_starts"],tail*3//8)
            self.assertEqual(strip["stats"]["tiles"],vocab*3//8)
            self.assertEqual(strip["stats"]["launches"],3*(vocab//104)+tail*3//8)
            validate(dict(ticks=strip["count"],spans=strip["spans"],waits=[]))
            for n in (0,1,60):
                turn=dict(generated=n+1,steps=n,prefill_ms=200,decode_ms=n*100,turn_ms=200+n*100)
                billed=replace_turn(turn,dual,strip)
                self.assertAlmostEqual(billed["turn_ms"]-turn["turn_ms"],230*(n+1)/46875)
        with self.assertRaises(ValueError):
            project(panel,"strips")
        r["cases"][3]["residual"]+=1
        with self.assertRaises(ValueError):
            signed_stream(r)

    def test_hqr_accounts_for_two_reads_and_one_pack(self):
        from scripts.test_haidass_qkv_reuse_log import receipt,runner,TARGET
        from .v6_stream_price import qkv_reuse
        r=runner.logs.verify(TARGET,receipt())
        p=qkv_reuse(r)
        self.assertEqual(p["metrics"]["checked_words"],86016)
        self.assertEqual([v["ids"] for v in p["paired"]["pairs"] if v["included"]],
                         [[2,3],[5,4],[6,7],[9,8],[10,11],[13,12]])
        r["cases"][2]["reformat"]=1
        with self.assertRaises(ValueError):
            qkv_reuse(r)

    def test_head_pipeline_pair_order_and_optional_overlap(self):
        from scripts.test_v6_head_pipeline import receipt,runner,TARGET
        from .v6_stream_price import head_pipeline
        r=runner.logs.verify(TARGET,receipt())
        score=head_pipeline(r)
        self.assertEqual(score["metrics"]["logits"],1664)
        self.assertEqual([p["ids"] for p in score["paired"]["a"]["pairs"]],[[4,5],[7,6],[9,8],[10,11]])
        self.assertEqual(score["metrics"]["a_saved_total"],0)
        r["cases"][6]["stamp"]["prime_end"]+=1
        with self.assertRaises(ValueError):
            head_pipeline(r)

    def test_value_pipeline_setup_lives_in_work(self):
        from scripts.test_v6_value_pipeline import receipt,runner,TARGET
        from .v6_stream_price import value_multi_panel
        r=runner.logs.verify(TARGET,receipt())
        price=value_multi_panel(r,pipeline=True)
        self.assertEqual(price["metrics"]["logits"],512)
        self.assertEqual(price["clocks"]["p"]["active"],r["cases"][3]["work"])
        r["cases"][1]["sp"]["out"]+=64
        with self.assertRaises(ValueError):
            value_multi_panel(r,pipeline=True)

    def test_ordered_value_pricing(self):
        from scripts.test_v6_value_q8 import receipt,runner
        from .v6_stream_price import value_panel
        data=runner.logs.verify("v6-value-q8",receipt())
        p=value_panel(data)
        self.assertEqual(p["details"]["a_saved"]["pairs"][1]["ids"],[4,5])
        self.assertEqual(p["clocks"]["t"]["bytes"],52224)
        data["cases"][6]["impl"]="c"
        with self.assertRaises(ValueError):
            value_panel(data)

    def test_body_scale_contrasts(self):
        from scripts.test_v6_body_scale import receipt,runner
        from .v6_stream_price import body_scale
        probe=runner.logs.verify("v6-body-scale",receipt())
        r=body_scale(probe)
        self.assertEqual(r["details"]["o"]["a_saved"]["pairs"][0]["ids"],[19,18])
        self.assertEqual(r["clocks"]["k10b1"]["s"]["bytes"],28416)
        probe["bands"]["k10b1"]["mask"]=0
        with self.assertRaises(ValueError):
            body_scale(probe)

    def test_two_row_post_prime_and_diag(self):
        from scripts.test_v6_paired_runs import pair,runner
        probe=runner.logs.verify("v6-prefill-pair",pair())
        r=prefill_pair(probe)
        self.assertEqual(r["metrics"]["gate4_steady_saved"],0)
        self.assertEqual(r["metrics"]["dn4_weight_bytes_removed"],18432)
        probe["cases"][1]["weights"]*=2
        with self.assertRaises(ValueError):
            prefill_pair(probe)

    def test_signed_pi_work_plus_join(self):
        from scripts.test_v6_paired_runs import signed,runner
        probe=runner.logs.verify("v6-signed-pi",signed())
        r=signed_pi(probe)
        self.assertEqual(r["metrics"]["dn6_d_busy_at_work_end"],4)
        self.assertEqual(r["metrics"]["head6_a_saved_total"],0)
        self.assertEqual(r["fixed_minus_legacy"]["i"]["pairs"][0]["ids"],[32,40])
        probe["cases"][1]["epilogue"]+=1
        with self.assertRaises(ValueError):
            signed_pi(probe)

    def test_rsp_value_charges_work_once(self):
        from .v6_stream_price import rsp_value_panel
        from scripts.test_v6_value_rsp import receipt,runner,TARGET
        r=runner.logs.verify(TARGET,receipt())
        score=rsp_value_panel(r)
        self.assertEqual(score["details"]["edge"]["pairs"][0]["ids"],[9,8])
        self.assertFalse(score["details"]["regular"]["pairs"][0]["included"])
        self.assertEqual(score["clocks"]["edge"]["act"],r["prep"]["edge"]["act"])
        with self.assertRaises(ValueError):
            rsp_value_panel(r,a12=True)
        a12=receipt().replace(b"V6R,",b"V6A,").replace(b"v6vrsp28",b"v6a12val")
        alt=rsp_value_panel(runner.logs.verify("v6-value-a12",a12),a12=True)
        self.assertEqual(alt["metrics"],score["metrics"])
        self.assertIn("A12",alt["scope"])
        r["cases"][3]["stamp"]["work_start"]+=1
        with self.assertRaises(ValueError):
            rsp_value_panel(r)

    def test_rollover_and_warm_pair(self):
        r=bank_panel(synthetic())
        self.assertEqual(r["bank_savings"], {"gate4":4,"dn4":4})
        self.assertEqual(r["metrics"]["gate4_positive_pairs"],3)
        self.assertFalse(r["details"]["dn4"]["pairs"][0]["included"])
        self.assertEqual(r["details"]["gate4"]["pairs"][0]["wall"],19)

    def test_changes_to_work_are_not_normalized_away(self):
        for key in ("wall","tail","launches","out"):
            r=synthetic()
            r["cases"][3][key]+=1
            with self.assertRaises(ValueError):
                bank_panel(r)

    def test_negative_and_positive_pair(self):
        r=deltas([dict(id=i,total=v) for i,v in enumerate([10,13,4,8])],
                 ("total",),[(0,1),(3,2)],0)
        self.assertEqual(r["ranges"]["total"],[-3,4])
        self.assertEqual(r["median"]["total"],.5)

    def test_replay_excluded(self):
        with self.assertRaises(ValueError):
            score(dict(target="v6-consumer-stream",state="v6-consumer-stream",
                       status="complete",result=synthetic(),evidence="offline-replay"))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
