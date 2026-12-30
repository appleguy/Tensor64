"""Check a CPU data placement pair without changing or pricing a schedule."""
from collections import Counter


def _map(nm, symbol, lo, hi):
    """Compare even unsized labels and duplicate local symbols, independent of order."""
    fixed = Counter()
    names = {symbol, "__t64_data_lo", "__t64_data_hi", "__bss_start", "__bss_end"}
    found = {}
    for line in nm.splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) not in (3, 4):
            raise ValueError("expected sized SDK nm, including linker labels")
        kind, name = fields[-2:]
        address = int(fields[0], 16)
        if address >> 32 == 0xffffffff:
            address &= 0xffffffff
        size = int(fields[1], 16) if len(fields) == 4 else None
        if name in names:
            if name in found:
                raise ValueError("ambiguous data slot symbol")
            found[name] = address
        if name == symbol:
            if kind not in ("B", "b") or not size:
                raise ValueError("expected a sized BSS object")
            address = None  # only the target address is allowed to differ
            length = size
        else:
            cached = address-0x20000000 if 0xa0000000 <= address < 0xc0000000 else address
            if size and cached < hi and cached + size > lo:
                raise ValueError("another symbol occupies the data reservation")
        fixed[address, size, kind, name] += 1
    if (found.keys() != names or (found["__t64_data_lo"], found["__t64_data_hi"]) != (lo, hi)
            or not found["__bss_start"] <= lo < hi <= found["__bss_end"]
            or not any(k in ("T", "t") and n for _, n, k, _ in fixed)):
        raise ValueError("missing text or inconsistent linked data slot")
    return fixed, found[symbol], length


def verify_pair(nm_a, nm_b, spec_a, spec_b, *, cpu_only, geometry):
    """cpu_only names the exact object independently verified to have no DMA uses.

    The paired maps establish symbol placement only. Workload, actions and
    executable content remain the caller's responsibility.
    """
    if (spec_a.get("schema") != "data-slot-v1" or not isinstance(cpu_only, str) or
            not cpu_only or spec_a.get("symbol") != cpu_only or
            spec_a.get("section") != ".bss." + cpu_only or not spec_a.get("object") or
            "offset" not in spec_a or spec_b != dict(spec_a, offset=spec_b.get("offset"))):
        raise ValueError("expected the same independently verified CPU-only object and slot")
    g = geometry
    lo, size, padding = spec_a["row_base"], spec_a["capacity"], spec_a["reservation"]
    align, legal = spec_a["alignment"], spec_a["legal_offsets"]
    if (min(g.banks, g.bank_bytes, g.row, g.d_line, g.d_sets) <= 0 or g.bank_bytes % g.row
            or any(type(n) is not int for n in (lo, size, padding, align, *legal))
            or size <= 0 or padding < 0 or align <= 0 or align & (align-1)
            or any(n < 0 or n > padding or (lo+n) % align for n in legal)):
        raise ValueError("invalid data slot geometry")
    hi = lo + size + padding
    bank, start = divmod(lo - g.base, g.bank_bytes)
    row = start // g.row
    if not 0 <= bank < g.banks or start % g.row + hi-lo > g.row:
        raise ValueError("data slot crosses a modeled row")
    fixed, a, width = _map(nm_a, cpu_only, lo, hi)
    other, b, _ = _map(nm_b, cpu_only, lo, hi)
    if fixed != other:
        raise ValueError("non-target symbols or object size changed")
    for address, spec in ((a, spec_a), (b, spec_b)):
        offset = spec["offset"]
        if (type(offset) is not int or offset not in legal or address != lo + offset
                or width > size):
            raise ValueError("linked CPU object differs from the declared placement")
    indices = [(p // g.d_line) % g.d_sets for p in (a,b)]
    if a % g.d_line != b % g.d_line or indices[0] == indices[1]:
        raise ValueError("expected different D indices at the same byte within a line")
    return dict(symbol=cpu_only, slot=[lo, hi], bank=bank, row=row,
                addresses=[a, b], size=width, lane=a % g.d_line, indices=indices)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from step5r2 import GEOMETRY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", required=True, help="independently reviewed object name")
    for field in ("nm_a", "spec_a", "nm_b", "spec_b"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    try:
        result = verify_pair(args.nm_a.read_text(), args.nm_b.read_text(),
                             json.loads(args.spec_a.read_text()), json.loads(args.spec_b.read_text()),
                             cpu_only=args.cpu_only, geometry=GEOMETRY)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(dict(decision="matched symbol placement", **result)))
