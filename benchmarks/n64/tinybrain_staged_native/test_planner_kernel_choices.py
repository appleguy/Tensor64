"""Host-only binding checks. The existing V6 actions are loaded in place."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import planner_kernel_choices as pc
from v_kernel_choice import STOCK, PAIRED, FOLD, DIGESTS


class KernelBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent / "development/v6"
        paths = {k:root/p for k,p in pc._read(root/"bundle.json")["inputs"].items()}
        cls.program = pc._read(paths['imem-plan'])
        cls.model = pc._read(paths["model-description"])
        cls.waves = pc._read(paths["token-waves"])
        cls.split = pc._read(paths["split-schedule"])
        cls.schedule = paths["split-schedule"]
        cls.cold = paths["cold-schedule"]
        cls.workload = pc.default_workload()
        cls.table = [0x80090000,0x80090400]
        cls.nm = "80090000 00000400 r tb_pk_value_parts\n"

    def bind(self, kernel, *, schedule=None, nm=None, prior=None, **opts):
        program = dict(v_kernel=kernel)
        if kernel == FOLD:
            program.update(v_fold_table=self.table)
        memory = dict(self.waves["memory"])
        if prior:
            memory["read_only_arena"] = prior
        return pc._value(opts,program,self.model,schedule or self.split,self.cold,
                         dict(self.waves,memory=memory),self.workload,list(self.waves["layout"]),
                         self.nm if nm is None else nm)

    def test_unpriced_preserves_admitted_incumbent(self):
        for kernel in (STOCK, PAIRED, FOLD):
            selected, split, _ = self.bind(kernel,prior=self.table)
            self.assertEqual(selected["v_kernel"],kernel)
            self.assertEqual(selected.get("v_fold_table"),self.table if kernel==FOLD else None)
            self.assertIs(split,self.split)
        selected,_,_ = self.bind(FOLD,prior=self.table,v_policy="stock")
        self.assertEqual(selected,dict(v_kernel=STOCK))

    def test_table_requires_both_plan_and_link(self):
        for kw in (dict(),dict(prior=self.table,v_arena=None),
                   dict(prior=self.table,v_arena=[0x80091000,0x80091400]),
                   dict(prior=self.table,nm=""),dict(prior=self.table,nm=self.nm+"80090200 00000010 B live\n")):
            self.assertEqual(self.bind(FOLD,**kw)[0],dict(v_kernel=STOCK))

    def test_invalid_fold_without_evidence_relinks_stock(self):
        import joint_imem_v8 as imem
        selected, split, info = self.bind(FOLD, prior=self.table, nm="")
        self.assertIn("stock requires ordinary relink", info["reason"])
        self.assertIs(split, self.split)
        class Plan:
            def read_text(self):
                return json.dumps(dict(KernelBinding.program, **selected))
        bound = imem.load(Plan(), self.model)
        self.assertEqual(bound.v_kernel, STOCK)
        self.assertIsNone(bound.v_fold_table)

    def test_selected_schedule_and_changed_prices(self):
        evidence = {k:dict(ordered=True,linked_zhash=d) for k,d in DIGESTS.items()}
        evidence[FOLD].update(fold_linked=True,fold_symbol=self.table[0])
        proof = dict(evidence=evidence,occupied=[[0x80010000,0x80020000]],
                     schedules={"base":str(self.schedule.resolve())})
        rows = [dict(value_kernel=k,schedule="base",kernel_ticks=t,sd_ticks=1,pi_ticks=2,other_ticks=3)
                for k,t in ((STOCK,300),(PAIRED,200),(FOLD,100))]
        read = pc._read
        def inputs(path):
            if str(path)=="prices":
                return dict(fitted=dict(candidates=rows))
            return proof if str(path)=="proof" else read(path)
        opts = dict(v_prices="prices",v_evidence="proof",v_arena=self.table)
        with patch.object(pc,"_read",side_effect=inputs):
            self.assertEqual(self.bind(STOCK,**opts)[0]["v_kernel"],FOLD)
            rows[2]["kernel_ticks"] = 400
            self.assertEqual(self.bind(STOCK,**opts)[0]["v_kernel"],PAIRED)
            rows[0]["kernel_ticks"] = 1
            self.assertEqual(self.bind(PAIRED,**opts)[0]["v_kernel"],STOCK)
            chosen, _, record = self.bind(FOLD,prior=self.table,nm="",**opts)
            self.assertEqual(chosen,dict(v_kernel=STOCK))
            self.assertIn(STOCK+" requires ordinary relink",record["reason"])
            unmatched = dict(self.split,active_demand=True)
            self.assertEqual(self.bind(PAIRED,schedule=unmatched,**opts)[0]["v_kernel"],PAIRED)

    def test_ap_skips_unjoined_schedule(self):
        for whole in (dict(rolling_pages=[0]),dict(rolling_pages=[0]*4,matrix_handoffs=[1])):
            self.assertIsNone(pc._prep({},self.split,None,None,None,None,None,whole,True)[0])


# Author · Console active_runtime · Codex GPT-6 · session ID unavailable

