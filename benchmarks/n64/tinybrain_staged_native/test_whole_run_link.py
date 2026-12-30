"""Fixed BSS placement composed with the staged SDK's existing linker script."""
import unittest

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
