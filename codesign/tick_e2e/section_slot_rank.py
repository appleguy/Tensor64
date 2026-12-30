"""Enumerate aligned start offsets in a fixed linker section reservation."""


def legal_offsets(slot, *, first=0, holes=()):
    """Return admissible candidate offsets in ascending order.

    Each candidate keeps the footprint capacity plus reservation. An explicit
    manifest list further limits selection. Holes exclude half-open ranges of
    start offsets, and first is rounded up to the next aligned start.
    """
    if slot.get("schema") != "section-slot-v1":
        raise ValueError("expected a section-slot-v1 manifest")
    alignment, capacity, reservation = (slot[k] for k in ("alignment", "capacity", "reservation"))
    if (any(type(n) is not int for n in (alignment, capacity, reservation, first))
            or alignment < 4 or alignment & (alignment - 1)
            or capacity <= 0 or capacity % alignment or reservation < 0 or reservation % alignment
            or first < 0):
        raise ValueError("invalid fixed section slot geometry")
    allowed = slot.get("legal_offsets")
    if allowed is not None:
        if (not isinstance(allowed, (list, tuple)) or not allowed
                or any(type(n) is not int or not 0 <= n <= reservation or n % alignment for n in allowed)
                or len(set(allowed)) != len(allowed)):
            raise ValueError("invalid manifest slot offsets")
        allowed = set(allowed)
    holes = tuple(holes)
    if any(type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= reservation + 1
           for lo, hi in holes):
        raise ValueError("invalid section slot hole")
    start = (first + alignment - 1) // alignment * alignment
    return tuple(offset for offset in range(start, reservation + 1, alignment)
                 if (allowed is None or offset in allowed)
                 and not any(lo <= offset < hi for lo, hi in holes))


def row_contrasts(domain, control, landing, transfers, geometry, *, excluded=()):
    """Rank existing cells that only move one landing at fixed issue order.

    A cell is (section offset, row index). Transfers are (landing-relative
    byte offset, padded byte length). Rank by row touches, displacement,
    then cell identity. These counts carry no controller timing price.
    """
    from .joint_precision import Access, split

    offset, row = control
    control_row = domain["rows"][row]
    windows = control_row["windows"]
    lo, hi = windows[landing]
    transfers = tuple(transfers)
    if not transfers or any(start < 0 or size <= 0 or start + size > hi - lo
                            for start, size in transfers):
        raise ValueError("transfer exceeds the matched landing")
    excluded = {*excluded, control}
    ranked = []
    for cell in domain["cells"]:
        key = (cell["offset"], cell["row"])
        if key[0] != offset or key in excluded:
            continue
        candidate = domain["rows"][key[1]]
        if candidate["issues"] != control_row["issues"]:
            continue
        candidate_windows = candidate["windows"]
        if (len(candidate_windows) != len(windows)
                or any(a != b for i, (a, b) in enumerate(zip(windows, candidate_windows))
                       if i != landing)):
            continue
        start, end = candidate_windows[landing]
        if start == lo or end - start != hi - lo or not (
                geometry.base <= start < end <= geometry.base + geometry.banks * geometry.bank_bytes):
            continue
        touches = sum(len(tuple(split(geometry, Access(0, 0, "PI", start + relative, size))))
                      for relative, size in transfers)
        ranked.append((touches, abs(start - lo), key))
    return tuple((key, touches) for touches, _, key in sorted(ranked))
