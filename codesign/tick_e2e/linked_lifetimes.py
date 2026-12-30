"""Bind linked static allocations to Tick's physical placement obstacles."""

from .joint_homes import Home


def _union(ranges):
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(hi, merged[-1][1])
        else:
            merged.append((lo, hi))
    return merged


def bind(symbols, pins, views=(), *, landing_windows=()):
    """Partition fixed allocations around explicitly admitted landing views.

    Symbols map to checked half-open linked ranges. Pins map parent symbols
    to Tick acquire/release IDs. An empty pair pins for the whole wave.
    Views use joint_homes.View and may describe overlapping aliases of one
    parent. Supply the complete guarded landing windows from the caller's
    grant. Their ownership is checked by the physical allocator per transfer.
    All remaining bytes stay pinned. Alias and parent storage count once.
    """
    parents = []
    for name, (birth, release) in pins.items():
        lo, hi = symbols[name]
        if not 0 <= lo < hi or bool(birth) != bool(release):
            raise ValueError("invalid linked lifetime: " + name)
        parents.append((lo, hi, name, birth, release))
    parents.sort()
    if any(left[1] > right[0] for left, right in zip(parents, parents[1:])):
        raise ValueError("overlapping pins must share an explicit parent")

    identified = set()
    by_parent = {name: [] for name in pins}
    for view in views:
        if view.name in identified or view.parent not in pins:
            raise ValueError("duplicate view or unknown static parent")
        lo, hi = symbols[view.parent]
        start = lo+view.offset
        stop = start+view.size
        if not lo <= start < stop <= hi:
            raise ValueError("landing view escapes its static parent")
        # A linked symbol for the view must match the declared alias.
        if view.name in symbols and symbols[view.name] != (start, stop):
            raise ValueError("landing view differs from linked range")
        identified.add(view.name)
        by_parent[view.parent].append((start, stop))

    windows = tuple(sorted(landing_windows))
    if (any(not 0 <= lo < hi for lo, hi in windows)
            or any(left[1] > right[0] for left, right in zip(windows, windows[1:]))):
        raise ValueError("invalid or overlapping landing grant windows")
    homes = []
    for lo, hi, name, birth, release in parents:
        allowed = _union(by_parent[name])
        cuts = []
        for start, stop in windows:
            if start < hi and lo < stop:
                if not any(a <= start < stop <= b for a, b in allowed):
                    raise ValueError("landing grant intersects a fixed allocation: " + name)
                cuts.append((start, stop))
        intervals = zip((lo, *(stop for _, stop in cuts)),
                        (*(start for start, _ in cuts), hi), strict=True)
        for start, stop in intervals:
            if start < stop:
                key = f"{name}+{start-lo:x}" if cuts else name
                homes.append(Home(key, start, stop-start, (start,), birth=birth, release=release))
    return tuple(homes)
