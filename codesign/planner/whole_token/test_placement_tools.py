import unittest

from addresses import assign
from codesign.planner.whole_token.link_layout import choose, emit, eviction_names, proposal_collisions, relink_moves, sections
from solve_reply import solve
from test_places import MACHINE, small


class PlacementTools(unittest.TestCase):
    def test_live_overlap_is_refused_and_boundary_reuse_is_allowed(self):
        priced = {"memory": {"rdram": {"base": 0x80000400, "capacity": 128, "alignment": 64,
                                        "reserved": [{"address": 0x80000400, "bytes": 64}]}},
                  "buffers": {"left": {"space": "rdram", "bytes": 64, "address": 0x80000440},
                              "right": {"space": "rdram", "bytes": 64}}}
        plan = {"lifetimes": {"left": {"start": 0, "end": 2}, "right": {"start": 1, "end": 3}}}
        with self.assertRaisesRegex(ValueError, "buffers do not fit"):
            assign(plan, priced)
        plan["lifetimes"]["right"]["start"] = 2
        found = assign(plan, priced)["buffers"]
        self.assertEqual(found["left"]["address"], found["right"]["address"])

    def test_invented_model_plan_supplies_buffer_lifetimes(self):
        price = dict(source="fixture", sd_clock_mhz=100, pi=dict(default=dict(
            rate_MBps=50., fixed_us=20., handover_us=0., irq_us=None, cpu_us=0.)),
            sd=dict(default=dict(rate_MBps=40., fixed_us=300., jump_us=100., cpu_us=0.)))
        model = dict(small(), model="invented-placement-fixture")
        priced = dict(work=model, machine={**MACHINE, "build_prices": {"fixture": price}},
                      build="fixture", prompt_positions=3, words=3, start="cold",
                      memory={"rdram": {"base": 0x80400000, "capacity": 0x400000, "alignment": 64},
                              "cartridge": {"base": 0x12000000, "capacity": 0x100000, "alignment": 512,
                                            "windows": [(0x12080000, 0x12100000)]}})
        plan = solve(priced, minutes=.03, link_minutes=0, workers=2, log=lambda _: None)
        found = assign(plan, priced)["buffers"]
        self.assertEqual(plan["model"], "invented-placement-fixture")
        self.assertTrue(found)
        self.assertEqual(set(found), set(plan["buffers"]))
        for name, row in found.items():
            self.assertEqual(row["end"], plan["buffers"][name]["end"])
            self.assertEqual(row["address"] % row["alignment"], 0)
            if row["space"] == "cartridge":
                self.assertGreaterEqual(row["address"], 0x12080000)

    def test_known_cache_clash_is_named_and_separated_by_the_proposal(self):
        linked = """Linker script and memory map
.text 0x80000400 0x4040
 .text.a 0x80000400 0x20 a.o
 .text.b
                0x80004400 0x20 b.o
"""
        old, _ = sections(linked)
        pairs = [(32, 544, 19)]
        self.assertEqual(eviction_names(old, pairs, 32), [["*a.o(.text.a)", "*b.o(.text.b)", 19]])
        moves, result = choose(old, pairs, kind="code", output=".text",
                               start=0x80000500, end=0x80000600,
                               alignment=32, max_objects=2, seconds=2)
        self.assertEqual(result["objective"], 0)
        self.assertEqual(len(moves), 2)
        ld = emit("SECTIONS {\n    *(.text)\n}\n", "*(.text)", moves)
        new_map = ".text 0x80000400 0x400\n" + "".join(
            f" {section.name} {address:#x} {section.size:#x} {section.object}\n"
            for section, address in moves)
        for section, address in moves:
            self.assertIn(f"ABSOLUTE({address:#x})", ld)
            self.assertIn(section.selector, ld)
        new, _ = sections(new_map)
        translated, warnings = relink_moves(old, new, moves)
        self.assertEqual(len(translated), 2)
        self.assertFalse(warnings)
        self.assertNotEqual(*(new_address // 32 % 512 for _, _, new_address in translated))

    def test_projected_cache_addresses_must_not_alias_stationary_lines(self):
        old, _ = sections("""Linker script and memory map
.text 0x80000400 0x8060
 .text.hot 0x80000400 0x40 hot.o
 .text.next 0x80008420 0x20 next.o
""")
        hot, other = old
        self.assertTrue(proposal_collisions(old, [(hot, other.address)]))
        self.assertFalse(proposal_collisions(old, [(hot, other.address), (other, hot.address)]))
