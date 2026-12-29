"""Print step5r2 BSS placement proposals from the pinned input nm map."""

from dataclasses import dataclass
from pathlib import Path
import sys

from bank_search import Block, Landing, find_layout, read_nm, symbol_span


@dataclass(frozen=True)
class Step5Geometry:
    base: int = 0x80000000
    banks: int = 8
    bank_bytes: int = 0x100000
    row: int = 0x800
    d_line: int = 16
    d_sets: int = 512


GEOMETRY = Step5Geometry()
ARENA = "jp_landing_arena"
LANDINGS = (Landing("buffer", "buffer", 0x10000, 64),
            Landing("hp_second", ARENA, 0x10000, 64))


def read_step5_link(path):
    text = path.read_text()
    markers = {row[2]: int(row[0], 16) for line in text.splitlines()
               if len(row := line.split()) == 3 and row[2] in ("__bss_start", "__bss_end")}
    return read_nm(text), (markers["__bss_start"], markers["__bss_end"])


def compare(symbols, bss):
    solutions = {
        "linked": find_layout(symbols, (), LANDINGS, GEOMETRY, static=bss, separate=True),
        "same-bank within admitted link": find_layout(symbols, (), LANDINGS, GEOMETRY, static=bss, separate=False),
    }
    arena = symbol_span(symbols, ARENA)
    _, floor = symbol_span(symbols, "resident_mark")
    for separate, anchor, bank in ((True, "keys", 2), (False, "buffer", 3)):
        stop, _ = symbol_span(symbols, anchor)
        extent = arena[1] - arena[0]
        arena_start = (stop - extent) // GEOMETRY.row * GEOMETRY.row
        blocks = (Block("intervening BSS", (arena[1], stop), ((floor, arena_start),), 0x200),
                  Block(ARENA, arena, ((arena_start, arena_start + extent),), GEOMETRY.row))
        landings = (LANDINGS[0], Landing("hp_second", ARENA, 0x10000, 64, banks=frozenset({bank})))
        solutions[anchor] = find_layout(symbols, blocks, landings, GEOMETRY, static=bss, separate=separate)
    return solutions


def span_text(span):
    return f"[{span[0]:#010x}, {span[1]:#010x})"


def main(path):
    symbols, bss = read_step5_link(path)
    print(f"BSS {span_text(bss)}")
    for name, layout in compare(symbols, bss).items():
        if layout is None:
            print(f"{name}: infeasible")
            continue
        print(f"{name}: banks {layout.banks}")
        for label in ("buffer", "keys", ARENA, "hp_second"):
            print(f"  {label} {span_text(symbol_span(layout.symbols, label))}")
        for label, span in layout.blocks.items():
            print(f"  moved {label} to {span_text(span)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
