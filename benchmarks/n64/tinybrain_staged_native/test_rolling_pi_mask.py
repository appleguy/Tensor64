"""Selected PI timing must survive the checked mixed rolling reader."""
from copy import deepcopy
from dataclasses import replace
from itertools import combinations
import os
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from codesign.tick_e2e import joint_ring, whole_policy
from ring_pi_v8 import check
from test_ring_pi import fixture
from whole_queue_v6 import compile_credit, credit_patches, select_credit, select_ready_group


class RollingMaskTest(TestCase):
    def test_ready_adoption_preserves_posts_and_charges_lost_pi_overlap(self):
        from codesign.tick_e2e.prefix_timeline import PacketTime, RollingHostTime

        wave = fixture()
        group = dict(id="ready-compare", **whole_policy.record(wave, early_mask=(1, 3)))
        export = dict(rolling_pages=(0, 1, 2, 3), layout=(0, 1))
        prices = dict(boundary=2, boundary_ticks=31, publish_ticks=2, host_time=RollingHostTime())
        result = select_ready_group(export, group, [PacketTime(3, 14, 11)] * 4, target=3, **prices)
        self.assertEqual(result["selected"], "eager")
        eager, latest = (result["alternatives"][name] for name in ("eager", "after_release"))
        self.assertEqual([row for row in eager["actions"] if row[1] == "SD_ISSUE"],
                         [row for row in latest["actions"] if row[1] == "SD_ISSUE"])
        self.assertGreater(latest["timing"]["elapsed"], eager["timing"]["elapsed"])
        self.assertGreater(latest["timing"]["pi_wait"], eager["timing"]["pi_wait"])
        with self.assertRaisesRegex(ValueError, "no eager READY"):
            select_ready_group(export, group, [PacketTime(3, 14, 11)] * 4, target=2, **prices)

    @skipUnless(os.getenv("T64_Q4_PAIR"), "optional linked Q4W and split bundles")
    def test_credit_selector_bound_exports_and_guest_tables(self):
        from codesign.tick_e2e.prefix_timeline import PacketTime
        from joint_placement_v8 import load as load_placement
        from joint_ring_v8 import lower_pages
        from joint_whole_schedule import expert_document
        from mixed_issue_v8 import load as mixed_load

        root = Path(os.environ["T64_Q4_PAIR"]).resolve()
        if any(not (root/f"queue8-20261230/{n}.json").is_file() for n in ("four","eight")):
            self.skipTest("saved four/eight queue export fixtures are unavailable")
        bundle = root/"q4w-bind-20261230/auto-bound/bundle.json"
        inputs = json.loads(bundle.read_text())["inputs"]
        def read(key):
            return json.loads((bundle.parent/inputs[key]).read_text())
        description = read("model-description")
        placement = load_placement(bundle.parent/inputs["placement"],description=description)
        whole, mixed = read("whole-schedule"), read("mixed-issue-plan")
        four,eight = [json.loads((root/f"queue8-20261230/{n}.json").read_text())
                      for n in ("four","eight")]
        name = "experts.0.bypass"
        demand = {name:dict(full=1,partial=1,resident=1)}
        def prices(sd,pi,use):
            return {name:dict(packets=[PacketTime(sd,pi,use)]*28,boundary_ticks=3,
                              publish_ticks=1,source="synthetic test")}
        def select(exports, *, price=None, **kwargs):
            options = dict(objective="admitted elapsed ticks",placement=placement,
                           granted_pages=eight["rolling_pages"],granted_landings=four["layout"],
                           eligible_depths=[4,8],seconds=.5)
            options.update(kwargs)
            return select_credit(exports,demand,price if price is not None else prices(100,1000,100),
                                 **options)
        for depth,arm in ((4,four),(8,eight)):
            self.assertIs(select([arm],eligible_depths=[depth])["selected"],arm)
        choice = select([four,eight])
        tied_choice = select([four,eight],price=prices(1,1,1))
        self.assertIs(choice["selected"],eight)
        self.assertIs(tied_choice["selected"],four)
        resident = {name:dict(full=0,partial=0,resident=1)}
        tied = select_credit([four,eight],resident,prices(100,1000,100),
                             objective="admitted elapsed ticks",placement=placement,
                             granted_pages=eight["rolling_pages"],granted_landings=four["layout"],
                             eligible_depths=[4,8],seconds=.5)
        self.assertIs(tied["selected"],four)
        with patch("codesign.tick_e2e.joint_horizon.select_rows",
                   return_value=dict(index=1,status="FEASIBLE")):
            self.assertIs(select([four,eight])["selected"],four)

        reassigned = deepcopy(eight)
        reassigned["rolling_pages"].reverse()
        for group in reassigned["groups"]:
            for j,request in enumerate(group["requests"]):
                request["cart"] = reassigned["rolling_pages"][j%8]
        self.assertIs(select([eight,reassigned],eligible_depths=[8])["selected"],eight)
        for label, mutate in (
                ("stale ram",lambda x: x["groups"][0]["requests"][0].update(ram=0)),
                ("oversize SD",lambda x: x["groups"][0]["requests"][0].update(sectors=57)),
                ("oversize PI",lambda x: x["groups"][0]["requests"][0].update(pi_bytes=65537)),
                ("wrong slot",lambda x: [row.__setitem__(3,1-row[3]) for row in
                                         x["groups"][0]["actions"] if row[0] == 0])):
            bad = deepcopy(four)
            mutate(bad)
            with self.subTest(label=label), self.assertRaises(ValueError):
                select([bad])
            with self.subTest(label=label+" identical pair"), self.assertRaises(ValueError):
                select([bad,deepcopy(bad)])
        mismatched = deepcopy(eight)
        mismatched["groups"][1]["requests"][0]["valid_bytes"] -= 1
        with self.assertRaises(ValueError):
            select([four,mismatched])
        overlap = deepcopy(four)
        overlap["layout"][1] = list(overlap["layout"][0])
        for kwargs in (dict(granted_landings=overlap["layout"]),
                       dict(granted_landings=[(0,1),(2,3)]),
                       dict(granted_pages=four["rolling_pages"],eligible_depths=[8]),
                       dict(objective="other"), dict(seconds=float("inf")), dict(price={})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select([overlap] if kwargs.get("granted_landings") == overlap["layout"] else [eight],
                       **kwargs)

        controller = (Path(__file__).parent.parent/"tinybrain/v8_image_c_roll.h").read_text()
        for result in (tied_choice,choice):
            export = result["selected"]
            depth = len(export["rolling_pages"])
            with self.subTest(lowered_depth=depth):
                lowered, pages, _ = lower_pages(controller,placement,export["rolling_pages"],
                                                **export["rolling_domain"])
                self.assertEqual(lowered.startswith("#define V8R_CREDITS 8u\n"),depth == 8)
                self.assertIn(f"v8r_sources[{depth}]",lowered)
                selected = {g["id"]:g for g in export["groups"]}
                combined = deepcopy(whole)
                combined["groups"] = [selected.get(g["id"],g) for g in whole["groups"]]
                combined.update(rolling_pages=export["rolling_pages"],
                                rolling_domain=export["rolling_domain"])
                document = expert_document(combined,mixed,description,pages)
                token = SimpleNamespace(layout=tuple(map(tuple,whole["layout"])),memory=object())
                binding = mixed_load(document,description,token,"selected",mixed["q4s_mask"],
                                     credits=depth)
                for i,layer in enumerate(document["layers"]):
                    self.assertEqual(layer["bypass"]["selected"],
                                     selected[f"experts.{i}.bypass"]["actions"])
                self.assertIn("mx_bypass_roll",binding.bypass)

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
