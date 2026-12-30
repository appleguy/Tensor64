"""Fixed-witness text placement. No N64, solver or installed SDK required."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import planner_text_choice as text


class TextReplay(unittest.TestCase):
    def test_rank_uses_makespan_once_and_keeps_tie(self):
        costs = {17:dict(ticks=12), 21:dict(ticks=12), 39:dict(ticks=17)}
        self.assertEqual(text._rank(costs,21),21)
        costs[39]["ticks"]=11
        self.assertEqual(text._rank(costs,21),39)

    def bind(self, offsets=(0,32), prices="catalog"):
        options = dict(text_placement=dict(allowed_offsets=list(offsets), prices=prices))
        audit = {}
        with patch.object(text,"save") as save:
            text.bind_text_placement(files=self.files, options=options, out=self.root,
                                     audit=audit, bundle=self.bundle)
            return save.call_args.args[1] if save.called else None

    def setUp(self):
        self.root = Path(__file__).resolve().parent
        self.bundle = self.root/"bundle"
        self.initial = dict(schema="exec-down-v1",offset=0,reservation=32,reason="seed",priced=False)
        self.files = {"text-placement":self.root/"text"}
        self.rows = {0:dict(ticks=10,rom="a"*64,symbols="b"*64),
                     32:dict(ticks=9,rom="c"*64,symbols="d"*64)}

    def test_bound_choice_carries_expected_final_link(self):
        with patch("joint_kernel_choices.text_placement",return_value=self.initial), \
             patch.object(text,"_identity"),patch.object(text,"_replay",return_value=self.rows):
            d=self.bind()
        self.assertEqual((d["offset"],d["incumbent_offset"],d["priced"]),(32,0,True))
        self.assertEqual((d["rom"],d["symbols"]),("c"*64,"d"*64))

    def test_unknowns_retain_incumbent_and_no_link_claim(self):
        for exc in (ValueError("stale measured plan"), FileNotFoundError("missing price")):
            with patch("joint_kernel_choices.text_placement",return_value=self.initial), \
                 patch.object(text,"_identity"),patch.object(text,"_replay",side_effect=exc):
                row=self.bind()
                self.assertEqual((row["offset"],row["priced"]),(0,False))
                self.assertIn(str(exc),row["reason"])
                self.assertNotIn("rom",row)
        self.assertIsNone(self.bind(offsets=(32,)))
        self.assertIsNone(self.bind(prices=None))

    def test_incomplete_catalog_or_workload_never_prices(self):
        entries=[dict(offset=i,bundle="reported") for i in (0,32)]
        for offers,work in ((entries[:1],"w"), (entries+entries,"w"), (entries,"other")):
            table=dict(schema="exec-down-replay-v1",replay_input="config",candidates=offers)
            with patch.object(text,"_read",side_effect=[table,dict(activation_services="service"),
                                                        dict(workload=work)]), \
                 patch.object(text,"_candidate") as run, self.assertRaises(ValueError):
                text._replay(Path("prices"),[0,32],(dict(workload_info="w"),))
            run.assert_not_called()

    def test_real_binding_identity_compares_schedule_and_linked_grants(self):
        queue=dict(image="image",rolling_pages=list(range(8)),rolling_domain="domain")
        inputs={"text-placement":self.initial, "token-waves":dict(audit={"rows":[]},waves=[1]),
                "whole-schedule":dict(queue,rolling_pages=list(range(4))),
                "mixed-issue-plan":dict(linked="map",layout=[[1,2],[3,4]]),
                "imem-plan":dict(visits=[dict(pc=4)]),
                "kernel-choices":dict(queue_envelope="queue",router_confidence="cert",
                                      router_masks=[7],router_grant=[100,200])}
        files={k:self.root/k for k in inputs}
        doc=dict(inputs={k:k for k in inputs})
        backing=dict(queue=queue,cert="fixed",map="80000000 00010000 B hp_second")
        def read(path):
            value={**inputs, **backing, "bundle":doc}[path.name]
            return value if type(value)==str else json.dumps(value)
        with patch.object(Path,"read_text",read),patch.object(text,"_workload",return_value={}):
            ref=text._identity(self.bundle,files)
            inputs["token-waves"]["audit"]["rows"].append(2)
            self.assertEqual(text._identity(self.bundle,files),ref)
            for row,key,replacement in ((inputs["token-waves"],"waves",[2]),
                    (inputs["kernel-choices"],"router_grant",[101,200]),
                    (inputs["imem-plan"],"visits",[dict(pc=8)]),
                    (backing,"map","80000040 00010000 B hp_second"),
                    (queue,"rolling_pages",list(range(7))+[9])):
                before=row[key]
                row[key]=replacement
                self.assertNotEqual(text._identity(self.bundle,files),ref)
                row[key]=before

    def test_mismatched_expected_identity_cannot_enter_replay(self):
        with patch.object(text,"_read",return_value={"inputs":{"text-placement":"text"}}), \
             patch("joint_kernel_choices.text_placement",return_value=self.initial), \
             patch.object(text,"_identity",return_value="mismatch"), \
             patch("whole_token_v6.project") as project:
            with self.assertRaisesRegex(ValueError,"differs from final"):
                text._candidate(Path("config"),self.bundle,0,"actual")
            project.assert_not_called()


class SectionPlacement(unittest.TestCase):
    slot = dict(schema="section-slot-v1", object="test.o", section=".text.leaf", prefix=[],
                capacity=96, reservation=128, alignment=32, offset=32)
    rows = [dict(label="A", issues=[True]), dict(label="B", issues=[False])]

    def test_exploration_prefers_hot_contacts_then_body_and_stable_identity(self):
        def cell(i,off,loop,ret,body):
            return dict(row=i,offset=off,total_ticks=None,static_indices=dict(
                loop=loop,call_return=ret,body=body))
        examples = [cell(0,0,[1],[],[1]),cell(0,16,[],[1],[1]),
                    cell(0,32,[],[],[1,2,3]),cell(1,48,[],[],[1]),
                    cell(0,48,[],[],[1]),cell(1,64,[],[],[4])]
        summary = text.section_exploration(dict(cells=list(reversed(examples))))
        self.assertEqual([(s["row"],s["offset"]) for s in summary["suggestions"]],
                         [(0,48),(1,48),(1,64),(0,32),(0,16),(0,0)])

    def test_exploration_excludes_observations_holds_and_unknown_contacts(self):
        cell = dict(row=0,offset=0,total_ticks=None,
                    static_indices=dict(loop=[],call_return=[],body=[]))
        audit = dict(selected=1, cells=[cell,dict(cell,row=1,total_ticks=0),
                     dict(cell,offset=32),dict(cell,offset=64,static_indices=None),
                     dict(cell,offset=96,static_indices=dict(body=[],loop=[-1],call_return=[]))])
        before = json.dumps(audit)
        report = text.section_exploration(audit,held_out=[[0,32]])
        self.assertEqual(report["held_out"],[(0,32)])
        self.assertEqual(report["missing_contacts"],[(0,64),(0,96)])
        self.assertEqual(report["suggestions"],[dict(row=0,offset=0,
                         contacts=dict(body=0,loop=0,call_return=0))])
        self.assertEqual(json.dumps(audit),before)

    def test_exploration_cli_distinguishes_one_cell_from_an_entire_offset(self):
        cells = [dict(row=r,offset=o,total_ticks=None,static_indices=dict(
            loop=[],call_return=[],body=[])) for r in (0,1) for o in (32,64)]
        with patch.object(text,"_read",return_value=dict(cells=cells)):
            result = text._explore_cli(["--explore","audit.json","--hold-offset","0x20",
                                        "--hold-cell","1","64"])
        self.assertEqual(result["held_out"],[(0,32),(1,32),(1,64)])
        self.assertEqual([r["row"] for r in result["suggestions"]],[0])

    def test_geometry_and_no_implicit_price(self):
        slot, i, trace = text._rank_section(self.slot, self.rows, 1, first=1, holes=[(64,98)])
        self.assertEqual((slot["legal_offsets"],slot["offset"],i),([32,128],32,1))
        self.assertEqual(len(trace["cells"]),4)
        self.assertTrue(all(c["total_ticks"] is None and c["unpriced"] for c in trace["cells"]))
        sparse = dict(self.slot, legal_offsets=[0,32,64])
        self.assertEqual(text._rank_section(sparse,self.rows,0)[0]["legal_offsets"],[0,32,64])
        with self.assertRaises(ValueError):
            text._rank_section(sparse,self.rows,0,holes=[(31,33)])

    def test_only_joint_exposed_count_moves_the_choice(self):
        prices = {(96,"B"):15}
        def price(offset,row):
            n = prices.get((offset,row["label"]))
            return dict(basis="whole_phase",kernel_ticks=0,sd_ticks=0,pi_ticks=0,
                        other_ticks=n,rsp_cycles=900 if row["label"]=="B" else 0)
        def choose():
            spec,i,_ = text._rank_section(self.slot,self.rows,0,price=price)
            return spec["offset"],i
        self.assertEqual(choose(),(32,0))  # unpriced incumbent
        prices[32,"A"] = 15
        self.assertEqual(choose(),(32,0))  # exact tie
        prices[96,"B"] = 14
        self.assertEqual(choose(),(96,1))
        with self.assertRaisesRegex(ValueError,"already covers"):
            text._rank_section(self.slot,self.rows,0,price=lambda *_:dict(
                basis="whole_phase",kernel_ticks=1,sd_ticks=2,pi_ticks=0,other_ticks=10))

    def test_replay_replaces_actions_and_never_carries_prior_prices(self):
        old = dict(label="fixed",packing="resident",slots=3,issues=[True,True],early=True,
                   exposed_issue_ticks=3,exposed_contact_ticks=1)
        dense = dict(layout=[[0,16],[32,48]],waves=[dict(actions=["serial"],start=1,end=10)])
        policy = dict(bootstrap=[],selection=dict(rows=[old],index=0),groups=[
            dict(kind="expert",requests=[dict(ram=16)]),
            dict(kind="dense",requests=[dict(ram=16)],actions=["early"])])
        row = dict(old,program="linked",windows=dense["layout"],issues=[False])
        whole, mixed = {}, dict(layout=[[0,16],[16,32]])
        text._bind_warm(policy,whole,mixed,dense,row)
        self.assertEqual(whole["groups"][0]["requests"][0]["ram"],32)
        self.assertEqual(policy["groups"][1]["actions"],["serial"])
        self.assertEqual(policy["selection"]["rows"][0]["issues"],[True,False])
        self.assertFalse(dense["audit"]["rows"][0]["early"])
        for r in (policy["selection"]["rows"][0],dense["audit"]["rows"][0]):
            self.assertIsNone(r["wall"])
            self.assertNotIn("exposed_issue_ticks",r)
            self.assertNotIn("exposed_contact_ticks",r)

    def test_changed_text_alone_invalidates_dense_clock_witness(self):
        row = dict(label="A",packing="pinned",slots=1,issues=[True],early=True,
                   program="linked",windows=[[0,16],[16,32]],wall=5)
        candidate = (dict(layout=row["windows"],waves=[dict(
            actions=["post"],start=1,end=6,after=[["drain",6,7]])]),{})
        p = dict(bootstrap=[],selection=dict(rows=[row],index=0),
                 groups=[dict(kind="dense",requests=[],ticks=5)])
        paths = dict.fromkeys(("placement","whole-schedule","mixed-issue-plan"))
        self.assertFalse(text._control_docs(paths,candidate,row,changed=False))
        with patch.object(text,"_read",side_effect=[p,{},dict(layout=row["windows"])]):
            result = text._control_docs(paths,candidate,row,changed=True)
        wave, = result["token-waves"]["waves"]
        self.assertEqual(wave,dict(actions=["post"]))
        self.assertIsNone(result["placement"]["groups"][0]["ticks"])
        self.assertEqual(result["token-waves"]["audit"]["status"],"REPLAY")

    def test_measured_recipe_cannot_cross_sizing_maps(self):
        slot = dict(self.slot, legal_offsets=[32])
        manifest=Path("manifest")
        table=dict(schema="whole-run-v1",score="score",context={},
                   programs=[dict(text_placement=slot,symbols="different-sizing-map")])
        with patch.object(text,"_read",side_effect=[table,{}]), \
             patch.object(text.measured,"linked_bundle_identity",return_value=(
                 dict(schedule="ref"),"current","linked-sizing-map")), \
             patch.object(text.measured,"select_linked_bundle",
                          return_value=(None,dict(clocks={"ref":1}))), \
             self.assertRaisesRegex(ValueError,"different section recipe or sizing map"):
            text._section_prices(manifest,Path("bundle"),slot,self.rows,{},None,0)

    def test_text_only_replay_accepts_complete_regeneration_or_exact_donor(self):
        docs = {"token-waves":dict(actions=["PI_ISSUE"],wall=None),
                "precision-plan":dict(landing=[64,128])}
        paths = {k:Path("donor")/k for k in (*docs,"routes")}
        emitted = {**paths, **{k:Path("replay")/k for k in docs}}

        def check(recorded, *, index=0, offset=0x460):
            def changes(i, start):
                return docs if i!=0 or start!=0x100 else {}
            text._check_section_inputs(paths,recorded,0,index,offset,changes)

        with patch.object(text,"_read",side_effect=lambda p:docs[p.name]):
            check(paths)
            check(emitted)
            with self.assertRaises(ValueError):
                check(paths,index=1)
            with self.assertRaises(ValueError):
                check(emitted,offset=0x100)
            with self.assertRaisesRegex(ValueError,"precision-plan"):
                check({**emitted,"precision-plan":paths["precision-plan"]})
            with self.assertRaisesRegex(ValueError,"routes"):
                check(dict(emitted,routes=Path("other")))
        for drift in (dict(wall=1),dict(after=[]),dict(actions=["USE"])):
            with patch.object(text,"_read",return_value=dict(docs["token-waves"],**drift)), \
                 self.assertRaisesRegex(ValueError,"token-waves"):
                check(emitted)

    def test_page_contacts_follow_padded_bytes_and_landing(self):
        geometry = dict(base=0,banks=2,bank_bytes=128,row=32,
                        i_line=16,i_sets=2,d_line=8,d_sets=2)
        scout = dict(slot=["0x0","0x60"],linked=["0x0","0x20"])
        wave = dict(actions=[[0,"PI_ISSUE",0,1]],packets=[dict(bytes=32,valid=8)])
        docs = [(dict(layout=[[0,64],[b,b+64]],waves=[wave]),None) for b in (128,144)]
        cells = [dict(offset=i*16,row=i) for i in (0,1)]
        text._rdram_contacts(geometry,docs,[dict(metrics={})]*2,scout,cells)
        self.assertEqual([c["rdram"]["pi_page_contacts"] for c in cells],[1,2])
        self.assertEqual(cells[1]["rdram"]["text_bank_pages"],[(0,0),(0,1)])
        self.assertIsNone(cells[1]["rdram"]["service_ticks"])

    def test_priced_entry_requires_matching_driver_recipe_and_relink(self):
        original = dict(rom="old",final_symbols="old-map")
        winner = dict(variant="best",rom="new",final_symbols="linked")
        slot = dict(offset=64)
        checked = dict(variant="best",measured_reference="new",final_symbols="linked",
                       text_placement=slot,fallback=dict(measured_reference="old",final_symbols="old-map"))
        audit = dict(incumbent=dict(offset=32,row=0),selected=1,
                     cells=[dict(offset=32,row=0,diagnostic=original),
                            dict(offset=64,row=1,diagnostic=winner)])
        manifest = Path("measured.json")
        entry = text._measured_replay(manifest,checked,slot,audit)
        self.assertEqual(entry["driver_args"],
                         ["--measured-bundles",str(manifest.resolve()),"--objective","answer"])
        for drift in (dict(final_symbols="crossed"),dict(measured_reference="different"),
                      dict(variant="different"),dict(text_placement=dict(offset=32))):
            with self.assertRaisesRegex(ValueError,"disagree"):
                text._measured_replay(manifest,dict(checked,**drift),slot,audit)
