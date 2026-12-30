"""Fixed BSS placement composed with the staged SDK's existing linker script."""
from dataclasses import replace
import json
import unittest

from bss_portfolio import Comparison, ContactReplay, Observation, Offer, select
from whole_run_link import data_link, data_slot, verify_data_slot


class DataSlotTest(unittest.TestCase):
    spec = dict(schema="data-slot-v1", object="stats.o", section=".bss.count", symbol="count",
                capacity=36, reservation=2012, alignment=8, row_base=0x8034d800,
                offset=72, legal_offsets=[72, 264])
    sections = """0 .bss 00000040 0 0 0 2**4
1 .bss.head 00000020 0 0 0 2**3
2 .bss.count 00000024 0 0 0 2**3
3 .bss_extra 00000010 0 0 0 2**4"""
    nm = """8034d800 B __t64_data_lo
8034d848 00000024 b count
8034e000 B __t64_data_hi
8034e000 B __bss_end"""

    def test_portfolio_requires_matched_whole_run_win(self):
        scope = Comparison("prompt and trajectory", "handoff to handback", "ordinary", "same map", "firmware")
        baseline = Observation(scope, 70, "base receipt", "base image")
        low = Offer(self.nm, Observation(scope, 60, "low receipt", "low image", 0x8034d848),
                    headroom=1, rom="low image")
        high = Offer(self.nm.replace("8034d848", "8034d908"),
                     Observation(scope, 60, "high receipt", "high image", 0x8034d908),
                     headroom=2, rom="high image")
        offers = {72: low, 264: high}
        result = select(self.spec, offers, baseline=baseline)
        self.assertEqual(json.loads(result["sdk_extra_argv"][1])["offset"], 264)
        other = replace(baseline, comparison=replace(scope, firmware="another firmware"))
        self.assertEqual(select(self.spec, offers, baseline=other)["sdk_extra_argv"], [])
        tied = replace(baseline, wall_ticks=60)
        self.assertEqual(select(self.spec, offers, baseline=tied)["sdk_extra_argv"], [])
        self.assertEqual(select(self.spec, offers)["sdk_extra_argv"], [])
        with self.assertRaisesRegex(ValueError, "does not identify"):
            select(self.spec, {72: low, 264: replace(high, observation=low.observation)}, baseline=baseline)

    def test_exploration_emits_different_slots_for_different_prefixes(self):
        from codesign.tick_e2e.joint_precision import Access, Geometry, Precision

        geometry = Geometry(0x80000000, 8, 1 << 20, 2048, 32, 512, 16, 512)
        precision = Precision(geometry, (), (), None, {"wall": 1, "writeback": 20}, 1, ())
        replay = ContactReplay(precision, 2, 3, "synthetic contacts")

        def offers(stack):
            prefix = Access(0, 1, "W", stack, 4)
            return {offset: Offer(self.nm.replace("8034d848", format(self.spec["row_base"]+offset, "x")),
                                  contacts=(prefix, Access(2, 3, "R", self.spec["row_base"]+offset, 4)))
                    for offset in self.spec["legal_offsets"]}

        for stack, expected in ((0x807ff840, 264), (0x807ff900, 72)):
            result = select(self.spec, offers(stack), replay=replay, explore=True)
            self.assertEqual(json.loads(result["sdk_extra_argv"][1])["offset"], expected)
            self.assertEqual(result["reason"], "modeled_contact_exploration")
            self.assertEqual(select(self.spec, offers(stack), replay=replay)["sdk_extra_argv"], [])
        different = offers(0x807ff840)
        different[264] = replace(different[264], contacts=different[264].contacts[1:])
        result = select(self.spec, different, replay=replay, explore=True)
        self.assertEqual(result["sdk_extra_argv"], [])
        self.assertEqual(result["contact_replay"]["status"], "unequal_contact_coverage")
        bad_time = replace(replay, cut=3, end=2)
        result = select(self.spec, offers(0x807ff840), replay=bad_time)
        self.assertEqual(result["reason"], "ordinary_baseline")
        self.assertEqual(result["contact_replay"]["status"], "invalid_contact_replay")

    def link(self, sections):
        args = ["awk -v insert=arena '{print insert} {print}'", "staged",
                "OBJECTS = $(addprefix build/,first.o stats.o last.o)"]
        return data_link(args, "/sdk", spec=self.spec, base=lambda args, sdk: args,
                         inspect=lambda *args: sections)[0]

    def test_original_hole_and_sdk_bss_order(self):
        script = self.link(self.sections)
        # Plain .bss stays in the SDK's earlier wildcard. Non-dot suffixes
        # would disappear from .bss* if we excluded the object without them.
        self.assertNotIn("build/stats.o(.bss)", script)
        self.assertIn("build/first.o(.bss*) build/stats.o(.bss.head) . = ALIGN(8); "
                      ". = . + 36; build/stats.o(.bss_extra) EXCLUDE_FILE (build/stats.o) *(.bss*)", script)
        self.assertIn(". = . + 72; KEEP(build/stats.o(.bss.count))", script)
        self.assertIn("__t64_data_lo + 2048", script)
        self.assertIn("insert=arena", script)
        self.assertEqual(self.link(self.sections.replace("00000040", "00000000")), script)

    def test_input_mismatch(self):
        for bad in (self.sections.replace("count", "other"), self.sections + "\n" + self.sections,
                    self.sections.replace("00000024", "00000028"),
                    self.sections.replace("2**3", "2**4")):
            with self.assertRaises(ValueError):
                self.link(bad)

    def test_geometry(self):
        for change in (dict(row_base=0x8034d810), dict(reservation=2013), dict(offset=64),
                       dict(legal_offsets=[72, 2016]), dict(alignment=16),
                       dict(section=".bss.other"), dict(object="*.o")):
            with self.assertRaises(ValueError):
                data_slot(dict(self.spec, **change))

    def test_final_symbols(self):
        self.assertEqual(verify_data_slot(self.nm, self.spec), self.spec)
        for bad in (self.nm.replace("d848", "d908"), self.nm.replace(" b ", " D "),
                    self.nm.replace("00000024", "00000025"), self.nm + "\n" + self.nm,
                    self.nm.replace("8034e000 B __bss_end", "8034c030 B __bss_end")):
            with self.assertRaises(ValueError):
                verify_data_slot(bad, self.spec)
