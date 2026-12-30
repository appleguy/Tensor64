"""Exercise the producer and the emitted reader with no model files or device."""
import unittest

from codesign.tick_e2e.joint_residency import CatalogSpan
from codesign.tick_e2e.model_description import Packet
from codesign.tick_e2e.shape_placement import compile_prefixes, compile_slots, describe
from joint_placement_reader import compile_placement, layout_c


def shape(dense):
    doc = dict(schema="tick-model-v1", architecture="test", image="tiny", layers=7,
               routing="dense" if dense else "ranked",
               experts=0 if dense else 6, top_k=0 if dense else 2)
    packets = [Packet(key, CatalogSpan(key, "tiny", "weights", size, source),
                      offset, ("use",), "observed")
               for key, size, source, offset in (("a", 16, 128, 0), ("b", 8, 320, 16))]
    return describe(doc, [(5, "weights", 24, packets)],
                    {5: dict(alignment=8, guard_before=8, guard_after=8)})


def grant(lo, capacity):
    return dict(windows=[[lo, lo+capacity]], address_space="rdram",
                publication="admitted_visit", exclusions=[])


class ShapePlacement(unittest.TestCase):
    def test_joint_queue_prices_all_misses_and_pays_setup_once(self):
        from codesign.tick_e2e.shape_placement import PrefixTiming
        saved, setup = {5:{1:10,2:12}}, {5:{1:20,2:0}}
        profiles = [PrefixTiming(100,saved,setup), PrefixTiming(90,saved,setup,(16,))]
        def solve(decisions, **kwargs):
            return compile_prefixes(shape(False),grant(0,64),{5:[10,9]},{5:[1]},
                                    profiles=profiles,decisions=decisions,scale=10,**kwargs)
        short, a = solve(1)
        self.assertEqual((a["profile_index"],a["total_scaled_ticks"],a["setup_ticks"]),(0,880,0))
        self.assertEqual(short["slots"][0]["payload"],[8,32])
        long, b = solve(3)
        self.assertEqual((b["profile_index"],b["total_scaled_ticks"],b["setup_ticks"]),(1,2600,20))
        self.assertEqual(b["score"],400)
        self.assertEqual(long["slots"][0]["resident_packets"],1)
        self.assertEqual({b["extra_staging"][0][0],long["slots"][0]["payload"][0]},{8,40})
        self.assertEqual(solve(3,reserved=[(40,64)])[1]["profile_index"],0)
        with self.assertRaises(ValueError):
            solve(0)
        with self.assertRaises(ValueError):
            solve(1,staging=(16,))

    def test_preserve_full_plus_prefix_with_reserved_page(self):
        model = shape(False)
        plan, result = compile_prefixes(model, grant(0, 88), {5:[6,4]}, {5:[1]},
                                        reserved=[(40,56)], minimum_full={5:1})
        self.assertEqual(result["quotas"], [2])
        self.assertEqual(result["score"], 6*24+4*16)
        full, partial = plan["slots"]
        self.assertNotIn("resident_packets", full)
        self.assertEqual(full["allocation"], [0,40])
        self.assertEqual(partial["allocation"], [56,88])
        self.assertEqual(partial["resident_packets"], 1)
        self.assertEqual(partial["request_extents"], full["request_extents"])
        short, _ = compile_prefixes(model, grant(0,87), {5:[6,4]}, {5:[1]},
                                    reserved=[(40,56)], minimum_full={5:1})
        self.assertEqual(short["slots"], [full])

    def test_coverage_tradeoff_and_dense(self):
        memory = grant(0,64)
        for coverage, sizes in ((True,[16,16]), (False,[24])):
            plan,_ = compile_prefixes(shape(False),memory,{5:[10,1]},{5:[1]},coverage=coverage)
            self.assertEqual([s["payload"][1]-s["payload"][0] for s in plan["slots"]],sizes)
        dense,_ = compile_prefixes(shape(True),grant(0,32),{5:[1]},{5:[1]})
        self.assertIsNone(dense["slots"][0]["rank"])
        self.assertEqual(dense["slots"][0]["resident_packets"],1)
        for cut in (0,3,True):
            with self.assertRaises(ValueError):
                compile_prefixes(shape(True),memory,{5:[1]},{5:[cut]})

    def test_staging_and_retention_share_capacity(self):
        plan, audit = compile_prefixes(shape(False),grant(0,64),{5:[8,5]},{5:[1]},
                                       staging=[16], avoided_ticks={5:{1:11,2:12}})
        self.assertEqual(audit["score"],88)
        self.assertEqual(audit["quotas"],[1])
        addr,size = audit["extra_staging"][0]
        a,b = plan["slots"][0]["allocation"]
        self.assertTrue(addr+size+8<=a or b<=addr-8)

    def test_prefill_rank_quotas_preserve_shapes(self):
        from token_search_v6 import prefill_retention
        from codesign.tick_e2e.whole_selection import bind
        model = dict(image="demo",layers=2,experts=3,top_k=2,
                     expert_layers=[dict(layer=i,group="A",payload_bytes=64) for i in range(2)])
        slots = [dict(id=i,rank=0,payload=[i*64,(i+1)*64]) for i in range(2)]
        plan = dict(packed_image="demo",publication="prefill_once_through_stop",
                    layers=[dict(layer=i,slots=[i]) for i in range(2)],slots=slots)
        policy = dict(placement=plan,selection=dict(index=0,rows=[dict(slots=2,label="demo")]))
        policy["placement_rule"] = bind(policy,3)
        prompt = [(0,[0,1]),(0,[1,2]),(0,[0,2]),(1,[0,2])]
        result = prefill_retention(policy,model,prompt)
        self.assertEqual(result["placement_rule"]["quotas"],[0,2])
        self.assertEqual(result["placement"]["slots"][1]["payload"],[0,64])
        self.assertEqual(plan["layers"][0]["slots"],[0])
        for bad in (prompt[:-1],prompt+[(0,[0,0])],prompt+[(0,[0,3])]):
            with self.assertRaises(ValueError):
                prefill_retention(policy,model,bad)

    def test_guards_and_one_byte_shortfall(self):
        for dense in (True, False):
            model = shape(dense)
            for start, size in ((0, 40), (64, 40), (0, 39)):
                with self.subTest(dense=dense, start=start, size=size):
                    memory = grant(start, size)
                    plan, _ = compile_slots(model, memory, {5: [24]})
                    table = compile_placement(plan, model, memory)
                    self.assertEqual(table.covered, (False,)*5 + (True, False))
                    self.assertEqual(len(table.slots), int(size == 40))
                    self.assertIn("mrp_source(", layout_c(table))
                    if size == 40:
                        self.assertEqual(table.slots[0].allocation, (start, start+40))
                        self.assertEqual(plan["slots"][0]["rank"], None if dense else 0)

    def test_dense_has_no_second_rank(self):
        with self.assertRaises(ValueError):
            compile_slots(shape(True), grant(0, 80), {5: [24, 12]})

    def test_reader_rejects_wrong_footprint_and_grant(self):
        model, memory = shape(False), grant(0, 80)
        plan, _ = compile_slots(model, memory, {5: [24, 12]})
        self.assertEqual(len(compile_placement(plan, model, memory).slots), 2)
        with self.assertRaises(ValueError):
            compile_placement(plan, model, grant(0, 79))
        row = plan["slots"][0]
        row["request_extents"] = row["request_extents"][::-1]
        with self.assertRaises(ValueError):
            compile_placement(plan, model, memory)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
