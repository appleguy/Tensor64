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
