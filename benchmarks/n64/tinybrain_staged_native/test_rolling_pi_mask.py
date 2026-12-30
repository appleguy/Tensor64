"""Selected PI timing must survive the checked mixed rolling reader."""
from copy import deepcopy
from dataclasses import replace
from itertools import combinations
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from codesign.tick_e2e import joint_ring, whole_policy
from ring_pi_v8 import check
from test_ring_pi import fixture
from whole_queue_v6 import compile_credit, credit_patches


class RollingMaskTest(TestCase):
    @skipUnless(os.getenv("T64_Q4_PAIR"), "optional linked Q4W and split bundles")
    def test_matched_credit_actions(self):
        root = Path(os.environ["T64_Q4_PAIR"]).resolve()
        patches = credit_patches(Path(__file__).parent/"development/v6/tinybrain-search.json",
                                  root/"q4w-bind-20261230/auto-bound/bundle.json",
                                  root/"retention-20261230/linked-guest/bundle.json",
                                  range(0x107c0800,0x107e0801,0x8000))
        four,eight = patches["four"],patches["eight"]
        self.assertEqual(tuple(four["rolling_pages"]),eight["rolling_pages"][:4])
        self.assertEqual(four["layout"],eight["layout"])
        self.assertEqual(len(four["groups"]),12)
        for a,b in zip(four["groups"],eight["groups"],strict=True):
            self.assertEqual(a["id"],b["id"])
            self.assertEqual(joint_ring.advanced_ordinals(a["actions"]),
                             joint_ring.advanced_ordinals(b["actions"]))
            for group,patch,depth in ((a,four,4),(b,eight,8)):
                rows = group["actions"]
                self.assertEqual(check(rows,28,group["id"],2,16,depth),26)
                suffix = [(i-16,op,page,ram) for i,op,page,ram in rows if i>=16]
                self.assertEqual(check(suffix,12,group["id"],2,0,depth),11)
                self.assertEqual([r["cart"] for r in group["requests"]],
                                 [patch["rolling_pages"][i%depth] for i in range(28)])
            for x,y in zip(a["requests"],b["requests"],strict=True):
                self.assertEqual(dict(x,cart=y["cart"]),y)

    def test_every_subset_keeps_credit_packets_and_linked_slots(self):
        wave = fixture()
        serial = whole_policy.record(wave, early_mask=())
        self.assertEqual([r["ram"] for r in serial["requests"]],
                         [0x80002000, 0x80003000, 0x80002000, 0x80003000])
        for n in range(4):
            for mask in combinations(range(1, 4), n):
                with self.subTest(mask=mask):
                    result, rows = whole_policy.solve_wave(wave, early_mask=mask)
                    self.assertEqual(joint_ring.advanced_ordinals(rows), set(mask))
                    self.assertEqual(check(rows, 4, "exact", 2, 4), n)
                    self.assertEqual(result.traffic.pi_bytes, 2048)
                    self.assertEqual(result.traffic.sd_bytes, 2048)
                    row = whole_policy.record(wave, early_mask=mask)
                    self.assertEqual(row["requests"], serial["requests"])
                    self.assertEqual(row["actions"] != serial["actions"], bool(mask))

    def test_rejects_first_activation_crossing_and_conflicting_controls(self):
        wave = fixture()
        bounded = replace(wave, eligible=wave.eligible - {wave.requests[2].id})
        for mask in ((0,), (2,), (4,), (True,)):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "ineligible"):
                whole_policy.record(bounded, early_mask=mask)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            whole_policy.record(wave, ring_issue="serial", early_mask=(1,))

    def test_compiles_by_template_and_preserves_default(self):
        wave = fixture()
        inp = SimpleNamespace(physical={"phases": [dict(phase=1, expert_demand_unordered=[
            {"id": "v8.l0.e0.item"}])]}, phase_index=0,
            description={"expert_layers": [{"group": "HALF"}]}, ring_price={})
        key = "experts.0.bypass"
        managed = replace(wave, ring=replace(wave.ring, managed=True, close=False))
        reference = whole_policy.record(managed, early_mask=())
        groups = {key: reference, "native": {"id": "native"}}
        with patch("codesign.event_sim.v8_layer_replay.admit_layer", return_value=(None, None, ())), \
             patch("whole_queue_v6.v.batches", return_value=[(0, ())]), \
             patch("whole_queue_v6.Replay.rolling", return_value=wave), \
             patch("whole_queue_v6.price", return_value=wave):
            selected = deepcopy(groups)
            compile_credit(inp, (), {}, selected, 3, early_masks={key: (3,)})
            self.assertEqual(joint_ring.advanced_ordinals(selected[key]["actions"]), {3})
            self.assertEqual(check(selected[key]["actions"], 4, key, 2, 4), 1)
            self.assertEqual(selected[key]["requests"], reference["requests"])
            self.assertEqual(selected["native"], groups["native"])
            default = deepcopy(groups)
            compile_credit(inp, (), {}, default, 3)
            expected = whole_policy.record(managed)
            self.assertEqual(default[key]["actions"], expected["actions"])
            with self.assertRaisesRegex(ValueError, "name a bypass"):
                compile_credit(inp, (), {}, default, 3, early_masks={"native": ()})
            with self.assertRaisesRegex(ValueError, "exceeds hardware"):
                compile_credit(inp, (), {}, default, 8)

    def test_shape_without_admitted_misses(self):
        from token_search_v6 import complete_masks
        def make(layer, valid):
            return dict(id=f"experts.{layer}.bypass",
                        requests=[dict(role="gate", valid_bytes=valid, pi_bytes=512)] * 2,
                        actions=[[1,"PI_ISSUE",0,0],[0,"RELEASE",0,0]])
        groups = [make(0,340),make(1,340),make(2,472),dict(id="dense.v.0")]
        a,b,c = [g["id"] for g in groups[:3]]
        self.assertEqual(complete_masks(groups,{a:[]}),({a:[],b:[],c:[1]},[c]))
        with self.assertRaisesRegex(ValueError,"different issue masks"):
            complete_masks(groups,{a:[],b:[1]})

    def test_scout_reserves_each_shape(self):
        from mixed_issue_v8 import emit
        common = ((0, "USE", 0, 0),)
        variant = ((0, "USE", 0, 1),)
        def rows(last):
            return emit({"roll":[common,common,last]},"mx_bypass",["a","a","b"])
        for text in (rows(common), rows(variant)):
            self.assertEqual(text.count("static const struct jg_action "), 2)
            self.assertEqual(text.count("JV_LEN(mx_bypass_rows_0)"), 2)
            self.assertEqual(text.count("JV_LEN(mx_bypass_rows_1)"), 1)
