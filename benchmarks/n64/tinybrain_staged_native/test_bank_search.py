from pathlib import Path
import unittest

from bank_search import Block, Landing, Symbol, find_layout, read_nm, symbol_span
from step5r2 import ARENA, GEOMETRY, compare, read_step5_link


STEP5 = Path(__file__).resolve().parent / "development/v6/step5r2/link.nm"


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.static = GEOMETRY.base, GEOMETRY.base + 0x400000
        base = GEOMETRY.base
        self.symbols = read_nm(f"{base:08x} 0100 b arena\n{base + 0x20:08x} 0080 B payload\n")
        right = (base + 0x100010, base + 0x100150)
        self.block = Block("arena", (base, base + 0x100), (right,), 64)

    def test_alignment_guard_and_reserved_ranges(self):
        base = GEOMETRY.base
        guard = Landing("payload", "arena", 0x80, 32, 32, 96)
        result = find_layout(self.symbols, (self.block,), (guard,), GEOMETRY, static=self.static)
        self.assertEqual(result.landings, ((base + 0x100060, base + 0x1000e0),))
        self.assertEqual(result.banks, (1,))
        self.assertIsNone(find_layout(self.symbols, (self.block,), (guard,), GEOMETRY,
                                       static=self.static, reserved=((base + 0x1000ff, base + 0x100100),)))
        too_large = Landing("payload", "arena", 0x80, 32, 32, 97)
        self.assertIsNone(find_layout(self.symbols, (self.block,), (too_large,), GEOMETRY, static=self.static))

    def test_protects_static_bound_and_sized_symbols(self):
        base = GEOMETRY.base
        cut = Symbol("other", (base + 0xf0, base + 0x110), "b")
        with self.assertRaisesRegex(ValueError, "cuts"):
            find_layout((*self.symbols, cut), (self.block,), (), GEOMETRY, static=self.static)
        with self.assertRaisesRegex(ValueError, "invalid relocation block"):
            find_layout(self.symbols, (self.block,), (), GEOMETRY, static=(base, base + 0x10000))

    def test_owner_cannot_straddle_banks(self):
        edge = GEOMETRY.base + GEOMETRY.bank_bytes
        symbols = (Symbol("arena", (edge - 0x80, edge + 0x80), "b"),
                   Symbol("payload", (edge, edge + 0x40), "B"))
        landing = Landing("payload", "arena", 0x40, 32)
        self.assertIsNone(find_layout(symbols, (), (landing,), GEOMETRY, static=self.static))

    def test_fixed_offsets_use_the_current_link(self):
        from bank_link import verify_offset
        from types import SimpleNamespace
        from token_inputs import TokenInputs
        for path in (STEP5, STEP5.parent / "scheduled/link.nm"):
            text = path.read_text()
            nm = {s.name: s.span for s in read_nm(text)}
            request = SimpleNamespace(landing_count=2, offsets=None)
            _, choices = TokenInputs.landings(request, nm)
            line, = (row for row in text.splitlines() if row.endswith(" hp_second"))
            self.assertEqual(len(choices), 34)
            for _, (_, (start, _)) in choices:
                offset = start - nm[ARENA][0]
                sized = text.replace(line, f"{start:08x}" + line[8:])
                verify_offset(sized, offset)
                with self.assertRaisesRegex(ValueError, "offset"):
                    verify_offset(sized, offset ^ 64)
            for offset in (-64, 1, 0x880):
                start = nm[ARENA][0] + offset
                with self.assertRaises(ValueError):
                    verify_offset(text.replace(line, f"{start:08x}" + line[8:]), offset)
            with self.assertRaisesRegex(ValueError, "geometry"):
                verify_offset(text + f"\n{nm[ARENA][0]:08x} 00000010 b other\n",
                              nm["hp_second"][0] - nm[ARENA][0])

    def test_step5_matched_arms(self):
        symbols, bss = read_step5_link(STEP5)
        candidates = compare(symbols, bss)
        self.assertIsNone(candidates["same-bank within admitted link"])
        self.assertEqual(candidates["linked"].banks, (3, 0))
        different, same = candidates["keys"], candidates["buffer"]
        self.assertEqual(different.banks, (3, 2))
        self.assertEqual(same.banks, (3, 3))
        self.assertEqual(different.landings, ((0x8031ac40, 0x8032ac40), (0x8024a700, 0x8025a700)))
        self.assertEqual(same.landings, ((0x8031ac40, 0x8032ac40), (0x8030a700, 0x8031a700)))
        self.assertEqual(bss, (0x80098af0, 0x80342ed0))
        changed = {a.name for a, b in zip(different.symbols, same.symbols) if a != b}
        self.assertEqual(changed, {ARENA, "hp_second", "keys"})
        index_period = GEOMETRY.d_line * GEOMETRY.d_sets
        self.assertEqual(different.landings[1][0] % index_period, same.landings[1][0] % index_period)
        self.assertEqual(symbol_span(same.symbols, "keys"), (0x80249e40, 0x80309e40))


if __name__ == "__main__":
    unittest.main()
