"""Byte geometry shared by the N1 planner and the Tick cartridge models."""


def pi_cuts(start, size, page, *, cap=None, stride=None, origin=None):
    """Yield ordered (cart address, bytes) covering one contiguous source range.

    Page edges are absolute. Optional piece edges repeat every stride bytes
    from origin (default start), even after a split. A cap limits each new
    request independently. Timing, issue order and readiness belong to callers.
    """
    if start < 0 or size < 0 or page <= 0:
        raise ValueError("expected nonnegative cart range and positive page size")
    if (cap is not None and cap <= 0) or (stride is not None and stride <= 0):
        raise ValueError("cap and stride must be positive when specified")
    if origin is None:
        origin = start
    end = start + size
    while start < end:
        length = min(end - start, page - start % page)
        if stride is not None:
            length = min(length, stride - (start - origin) % stride)
        if cap is not None:
            length = min(length, cap)
        yield start, length
        start += length
