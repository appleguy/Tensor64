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
