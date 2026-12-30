"""Host-only coverage of V selection; no kernel build or device action."""
import json
from types import SimpleNamespace
import unittest

import v_kernel_choice as v


class VKernelChoiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.description = {"attention": [{"v": {"lookup_role": 3, "format": 3,
                                                  "rows": 64, "cols": 768}}]}
        cls.plan = {"q4s_mask": 63, "q6_down_backing": "scheduled"}

    def setUp(self):
        self.evidence = {name: {"linked_zhash": digest, "ordered": True}
                         for name, digest in v.DIGESTS.items()}
        self.base = (v.STOCK, "base")
        self.paired = (v.PAIRED, "t4")
        self.fold = (v.FOLD, "t4+t5")
        self.prices = {self.base: self.row(100), self.paired: self.row(80),
                       self.fold: self.row(60)}
        self.table = (0x80710000, 0x80710400)
        self.grant = (0x80700000, 0x80720000)
        self.evidence[v.FOLD].update(fold_linked=True, fold_symbol=self.table[0])

    @staticmethod
    def row(value):
        return dict(rsp_cycles=1, kernel_ticks=value, sd_ticks=0, pi_ticks=0, other_ticks=0)

    def choose(self, **kwargs):
        return v.select(self.plan, self.description, kwargs.pop("prices", self.prices),
                        self.base, kwargs.pop("evidence", self.evidence), **kwargs)

    def test_plan_selects_fold_and_preserves_other_fields(self):
        result, selected, audit = self.choose(fold_table=self.table, rdram_grant=self.grant, occupied=())
        self.assertEqual(selected, self.fold)
        self.assertEqual(result["v_kernel"], v.FOLD)
        self.assertEqual({k: val for k, val in result.items() if k != "v_kernel"}, self.plan)
        self.assertEqual(audit[selected]["total_ticks"], 60)

    def test_prices_and_resources_change_selection(self):
        self.assertEqual(self.choose()[1], self.paired)
        self.assertEqual(self.choose(fold_table=self.table, rdram_grant=self.grant)[1], self.paired)
        prices = dict(self.prices, **{})
        prices[self.paired] = self.row(200)
        result, selected, _ = self.choose(prices=prices)
        self.assertEqual(selected, self.base)
        self.assertNotIn("v_kernel", result)
        prices[self.base] = self.row(None)
        self.assertEqual(self.choose(prices=prices)[1], self.base)

    def test_compatibility_and_grant_rejections(self):
        evidence = dict(self.evidence)
        evidence[v.PAIRED] = {"linked_zhash": "stale", "ordered": True}
        self.assertEqual(self.choose(evidence=evidence)[1], self.base)
        self.assertEqual(self.choose(fold_table=(self.table[0] + 1, self.table[1] + 1),
                                     rdram_grant=self.grant, occupied=())[1], self.paired)
        self.assertEqual(self.choose(fold_table=self.table, rdram_grant=self.grant,
                                     occupied=(self.table,))[1], self.paired)
        evidence = dict(self.evidence)
        evidence[v.FOLD] = dict(evidence[v.FOLD], fold_linked=False)
        self.assertEqual(self.choose(evidence=evidence, fold_table=self.table,
                                     rdram_grant=self.grant, occupied=())[1], self.paired)
        with self.assertRaises(ValueError):
            self.choose(prices={("invalid", "base"): self.row(1)})

    def test_tie_preserves_incumbent(self):
        prices = {self.base: self.row(10), self.paired: self.row(10)}
        self.assertEqual(self.choose(prices=prices)[1], self.base)
        with self.assertRaises(ValueError):
            self.choose(prices={self.paired: self.row(1)})

    def test_inadmissible_incumbent_uses_only_linked_stock(self):
        program = dict(self.plan, v_kernel=v.FOLD)
        incumbent = (v.FOLD, "base")
        prices = {incumbent: self.row(1), self.base: self.row(10)}
        result, selected, audit = v.select(program, self.description, prices, incumbent,
                                            self.evidence)
        self.assertEqual(selected, self.base)
        self.assertEqual(result["v_kernel"], v.STOCK)
        self.assertIn("linked stock fallback", audit["incumbent_status"])
        with self.assertRaises(ValueError):
            v.select(program, self.description, {incumbent:self.row(1)}, incumbent,
                     self.evidence)

    def test_actual_split_lowering_uses_selected_schedule(self):
        class Source:
            def __init__(self, value): self.value = value
            def read_text(self): return json.dumps(self.value)
        def actions(early):
            return [[0,"SD_ISSUE",0,0], [0,"SD_READY",0,0], [0,"PI_ISSUE",0,0],
                    [0,"PI_JOIN_RESTORE",0,0]] + (
                    [[1,"SD_ISSUE",1,0],[0,"USE",0,0],[0,"RELEASE",0,0]] if early else
                    [[0,"USE",0,0],[0,"RELEASE",0,0],[1,"SD_ISSUE",1,0]]) + [
                    [1,"SD_READY",1,0],[1,"PI_ISSUE",1,0],[1,"PI_JOIN_RESTORE",1,0],
                    [1,"USE",1,0],[1,"RELEASE",1,0],[0,"KEEP",0,0],[1,"KEEP",1,0]]
        landing = [0x80320000,0x80330000]
        packets = [{"cart": 0x12000000+i*512, "pi_bytes": 512} for i in range(2)]
        groups = [{"layer":0,"role":role,"id":"cold.0."+role,"requests":packets}
                  for role in ("v", "head")]
        cold = Source({"image":"same", "landing":landing, "groups":groups})
        token = SimpleNamespace(layout=(tuple(landing),), waves=[SimpleNamespace(layer=0,role=r)
                                                                  for r in ("v","head")])
        def schedule(early):
            return Source({"schema":"tick-split-v1", "image":"same", "landing":landing,
                "chunks":[{"id":"cold.0."+role,"first":0,"count":2,
                           "backend":"split","actions":actions(early)}
                          for role in ("v", "head")]})
        schedules = {"base":schedule(False), "t4":schedule(True)}
        prices = {self.base:self.row(100), self.paired:self.row(80)}
        _, selected, _, table = v.bind(self.plan, self.description, prices, self.base,
                                       self.evidence, schedules, cold, token)
        self.assertEqual(selected, self.paired)
        self.assertLess(table.index("{1,JG_SD_ISSUE"), table.index("{0,JG_USE"))
        prices[self.base] = self.row(50)
        _, selected, _, table = v.bind(self.plan, self.description, prices, self.base,
                                       self.evidence, schedules, cold, token)
        self.assertEqual(selected, self.base)
        self.assertLess(table.index("{0,JG_USE"), table.index("{1,JG_SD_ISSUE"))
        artifact = {"fitted":{"candidates":[
            dict(self.row(100), value_kernel=v.STOCK, schedule="base"),
            dict(self.row(80), value_kernel=v.PAIRED, schedule="t4")]}}
        result, selected, audit, path, table = v.produce(
            self.plan, self.description, artifact, self.base, self.evidence, schedules, cold, token)
        self.assertEqual((result["v_kernel"], selected, path), (v.PAIRED, self.paired, schedules["t4"]))
        self.assertLess(table.index("{1,JG_SD_ISSUE"), table.index("{0,JG_USE"))
        result, selected, _, path, table = v.produce(
            self.plan, self.description, None, self.base, self.evidence, schedules, cold, token)
        self.assertEqual((result, selected, path), (self.plan, self.base, schedules["base"]))
        self.assertLess(table.index("{0,JG_USE"), table.index("{1,JG_SD_ISSUE"))
        fold_program = dict(self.plan, v_kernel=v.FOLD)
        fold_incumbent = (v.FOLD, "base")
        result, selected, audit, path, _ = v.produce(
            fold_program, self.description, None, fold_incumbent,
            self.evidence, schedules, cold, token)
        self.assertEqual((result["v_kernel"], selected, path),
                         (v.STOCK, self.base, schedules["base"]))
        self.assertIn("linked stock fallback", audit["incumbent_status"])
        with self.assertRaises(ValueError):
            v.produce(fold_program, self.description, None, fold_incumbent,
                      {v.FOLD:self.evidence[v.FOLD]}, schedules, cold, token)
        artifact["fitted"]["candidates"] = artifact["fitted"]["candidates"][1:]
        self.assertEqual(v.produce(fold_program, self.description, artifact, fold_incumbent,
                                   self.evidence, schedules, cold, token)[1], self.base)
        self.assertEqual(v.produce(self.plan, self.description, artifact, self.base,
                                   self.evidence, schedules, cold, token)[1], self.base)
        with self.assertRaises(ValueError):
            v.produce(self.plan, self.description, artifact, self.base, self.evidence,
                      {"t4":schedules["t4"]}, cold, token)
        schedules["base"].value["chunks"][0]["actions"][0][1] = "PI_ISSUE"
        with self.assertRaises(ValueError):
            v.bind(self.plan, self.description, prices, self.base,
                   self.evidence, schedules, cold, token)
        with self.assertRaises(ValueError):
            v.produce(self.plan, self.description, artifact, self.base,
                      self.evidence, schedules, cold, token)


if __name__ == "__main__":
    unittest.main()
