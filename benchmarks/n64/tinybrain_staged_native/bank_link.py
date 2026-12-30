"""Step5r2 input-section splice. Use the ordinary staged SDK stream."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import shlex

from step5r2 import compare, read_step5_link, ARENA
from bank_search import read_nm, symbol_span

BASE = Path(__file__).resolve().parent / "development/v6/step5r2/link.nm"


def model_inputs():
    """Object boundaries from the observed step5r2 SDK input section map."""
    symbols, bss = read_step5_link(BASE)
    # The shipped link.nm is a scout. The deployed observed 9c41b907
    # map adds one instruction to this hook within the original padding.
    extents = {"jl_v6_hook": (0x80022760, 0x80024138)}
    symbols = tuple(replace(s, span=extents[s.name]) if s.name in extents else s
                    for s in symbols)
    rows = []
    for obj, first, last in (("native", "sc_uses", "rh"),
                             ("v8_staged_file", "direct", "native"),
                             ("tinybrain", "exec_positions", "buffer")):
        lo = symbol_span(symbols, first)[0]
        hi = symbol_span(symbols, last)[1]
        for s in symbols:
            a,b = s.span
            if lo <= a < b <= hi and s.section == "b":
                rows.append((a,b-a,f"build/{obj}.o",f".bss.{s.name}"))
    return symbols,bss,rows


def splice(bank):
    symbols,bss,rows = model_inputs()
    anchor = {2:"keys", 3:"buffer"}[bank]
    proposal = compare(symbols, bss)[anchor]
    if proposal is None:
        raise ValueError("no eligible BSS relocation for requested bank")
    moved = proposal.blocks["intervening BSS"]
    arena = proposal.blocks[ARENA]
    before, after = symbol_span(symbols, ARENA)
    stop = symbol_span(symbols, anchor)[0]
    old = next(r for r in rows if r[0] == before)
    if old[1:] != (after-before, "build/native.o", ".bss.jp_landing_arena"):
        raise ValueError("unexpected arena input section")
    def selectors(start, end):
        return [f"{obj}({sec})" for a,_,obj,sec in rows if start <= a < end]
    def gap(n):
        if n < 0:
            raise ValueError("negative BSS gap")
        return f". = . + {n:#x};"
    lines = [*selectors(bss[0], before),
             gap(moved[0] - symbol_span(symbols, "resident_mark")[1]),
             *selectors(after, stop), gap(arena[0]-moved[1]),
             *selectors(before, after), gap(stop-arena[1])]
    return proposal, lines


def redirect(args, sdk, lines, *, before_ctors=False):
    # Only the final SDK make runs through here. Pass the modified script
    # on an inherited descriptor, leaving the SDK and makefile untouched.
    cmd = list(args)
    i = cmd.index("staged")
    fragment = shlex.quote(" ".join(lines))
    anchor = "^[[:space:]]*[.]ctors[[:space:]]*:" if before_ctors else "^[[:space:]]*[*][(][.]bss[*][)]"
    cmd[i-1] = ("exec 8< <(awk -v insert=" + fragment +
                " '/" + anchor + "/{print insert} {print}' " +
                shlex.quote(sdk+"/mips64-elf/lib/n64.ld") + "); " + cmd[i-1])
    cmd[i+1] += "\nN64_LDFLAGS := $(subst -Tn64.ld,-T/dev/fd/8,$(N64_LDFLAGS))\n"
    return cmd


def verify_offset(nm, offset):
    """Check an unspliced alias against this SDK link, independent of strip size."""
    from bank_search import find_layout
    from step5r2 import GEOMETRY, LANDINGS

    symbols = read_nm(nm)
    arena, limit = symbol_span(symbols, ARENA)
    start, end = symbol_span(symbols, "hp_second")
    if start - arena != offset or end - start != LANDINGS[1].size or end > limit:
        raise ValueError("secondary landing differs from the requested offset")
    # No movable blocks. Check both owners, including other sized aliases.
    if find_layout(symbols, (), LANDINGS, GEOMETRY, static=(GEOMETRY.base,
                   GEOMETRY.base + GEOMETRY.banks * GEOMETRY.bank_bytes)) is None:
        raise ValueError("invalid linked landing geometry")


def verify(nm, layout, offset):
    # The first link still names the original arena in its seed program.
    # The live alias must use the offset relative to the relocated arena.
    base, limit = symbol_span(layout.symbols, ARENA)
    size = layout.landings[1][1] - layout.landings[1][0]
    landing = base + offset, base + offset + size
    if offset < 0 or offset % 64 or landing[1] > limit:
        raise ValueError("secondary landing outside relocated arena")
    expected = tuple(replace(s,span=landing) if s.name=="hp_second" else s
                     for s in layout.symbols)
    diff = Counter(read_nm(nm))
    diff.subtract(expected)
    bad = [(s.name,hex(s.span[0]),d) for s,d in diff.items() if d]
    if bad:
        raise ValueError(f"sized symbol mismatch ({len(bad)}): {bad[:8]}")
    def markers(text):
        return {f[2]:f[0] for line in text.splitlines() if len(f:=line.split())==3
                and f[2] in ("__bss_start","__bss_end","_gp","_start")}
    if markers(nm) != markers(BASE.read_text()):
        raise ValueError("changed GP/entry/BSS")
    print("All sized symbols match", len(layout.symbols), markers(nm), layout.banks)
