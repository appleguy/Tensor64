"""Opt-in prefixes retain full demand and reuse the selected rolling schedule."""
import unittest
import json
from pathlib import Path

from joint_placement_reader import Placement, Slot, compile_placement, layout_c
from joint_prefix_v8 import suffix_tables
from joint_precision_v8 import actions_from
from test_shape_placement import compile_prefixes, compile_slots, shape, grant


class PrefixReader(unittest.TestCase):
    def test_common_descriptor_has_no_padded_ranks(self):
        full = Slot(2048, 784384, 4, 4, full_packets=28)
        partial = Slot(790528, 458752, 4, 4, 16, 28)
        a = Placement((full,), (0, 1), (True,))
        b = Placement((partial, full), (0, 2), (True,))
        left, right = layout_c(a, peer=b), layout_c(b, peer=a)
        self.assertEqual([s for s in left.splitlines() if "mr_plan=" not in s],
                         [s for s in right.splitlines() if "mr_plan=" not in s])
        self.assertIn("MRP_CAPACITY=2", left)
        self.assertIn("MR_COUNT ((unsigned)mr_start[MRP_LAYERS])", left)
        self.assertIn("{28},{0,1}", left)
        self.assertIn("{16,28},{0,2}", right)
        self.assertNotIn("790528", left)
        self.assertNotIn("mr_plan", layout_c(a))
        with self.assertRaisesRegex(ValueError, "coverage"):
            layout_c(a, peer=Placement((full,), (0, 1, 1), (True, False)))

    def test_model_supplies_full_length(self):
        model, memory = shape(False), grant(0, 40)
        model["layers"] = 1
        layer = model["expert_layers"][0]
        layer["layer"] = 0
        for packets in (2, 1):
            doc, _ = compile_slots(model, memory, {0: [24]})
            placement = compile_placement(doc, model, memory)
            self.assertEqual(placement.slots[0].full_packets, packets)
            self.assertIn("{%d},{0,1}" % packets, layout_c(placement, peer=placement))
            if packets == 2:
                layer["request_extents"].pop()
                layer["request_extents"][0].update(valid_bytes=24, padded_bytes=24, pi_bytes=24)

    def test_paired_whole_only_needs_v6_roles(self):
        from joint_placement_v8 import load
        from unittest.mock import Mock
        root = Path(__file__).parent/"development"/"v6"
        description = json.loads((root/"description_v8.json").read_text())
        path = root/"policy.json"
        self.assertTrue(all(s.full_packets == 28 and s.resident_packets is None
                            for s in load(path, description=description, paired=True).slots))
        description["expert_layers"][0]["packets"].pop()
        # Make the full slots agree with the changed model so only the V6
        # paired-reader shape constraint can reject it.
        plan = json.loads(path.read_text())["placement"]
        for slot in plan["slots"]:
            if slot["id"] in plan["layers"][0]["slots"]:
                slot["request_extents"].pop()
        changed = Mock()
        changed.read_text.return_value = json.dumps(plan)
        self.assertEqual(load(changed, description=description).slots[0].full_packets, 27)
        with self.assertRaisesRegex(ValueError, "V6 prefix-capable"):
            load(changed, description=description, paired=True)

    def test_guard_and_metadata(self):
        model, memory = shape(False), grant(0,88)
        doc, _ = compile_prefixes(model, memory, {5:[6,4]}, {5:[1]},
                                  reserved=[(40,56)], minimum_full={5:1})
        with self.assertRaises(ValueError):
            compile_placement(doc,model,memory)
        def read():
            return compile_placement(doc,model,memory,prefix_cuts=(1,))
        full, prefix = read().slots
        self.assertEqual((full.size,full.resident_packets), (24,None))
        self.assertEqual((prefix.size,prefix.resident_packets,prefix.allocation), (16,1,(56,88)))
        slot = doc["slots"][1]
        slot["guard_after"] += 8
        with self.assertRaises(ValueError):
            read()
        slot["guard_after"] -= 8
        slot["request_extents"] = slot["request_extents"][:1]
        with self.assertRaises(ValueError):
            read()

    def test_down_projection_of_rolling_actions(self):
        rows = []
        def emit(i,op):
            rows.append(f"    {{{i},JG_{op},{i%4},{i%2},0}},")
        for i in range(4):
            emit(i,"SD_ISSUE")
        for i in range(28):
            for op in ("SD_READY","PI_ISSUE","PI_JOIN_RESTORE"):
                emit(i,op)
            if i+4<28:
                emit(i+4,"SD_ISSUE")
            for op in ("USE","RELEASE"):
                emit(i,op)
        src = ("static const struct jg_action mx_bypass_rows_0[] = {\n"+
               "\n".join(rows)+"\n};\n"+
               "    {mx_bypass_rows_0, JV_LEN(mx_bypass_rows_0), mx_bypass_rows_0_slots},\n"*12)
        projected = actions_from(suffix_tables(src),"suffix_mx_bypass_rows_0")
        self.assertEqual(projected, [(i-16,op,page,ram)
                        for i,op,page,ram in actions_from(src,"mx_bypass_rows_0") if i>=16])
        with self.assertRaises(ValueError):
            suffix_tables(src.replace("17,JG_SD_ISSUE,1","17,JG_SD_ISSUE,0"))
        with self.assertRaises(ValueError):
            suffix_tables(src.replace("27,JG_RELEASE","27,JG_USE"))


# Author · tensor64-console · GPT-6 · 01a2befd-fafc-78b0-838a-f6a960f02b7d · trial-r79.1
