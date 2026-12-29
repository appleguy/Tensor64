"""Pack simultaneously retained objects in disjoint physical byte windows."""
from collections import defaultdict
from collections.abc import Mapping


class NoPlacement(ValueError):
    """The supplied objects cannot all fit."""


class SearchLimit(ValueError):
    """The search budget ended before finding or ruling out a placement."""


def _id(value):
    if type(value) is not str or not value:
        raise ValueError("IDs must be nonempty strings")
    return value


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected integer >= {minimum}, got {value!r}")
    return value


def _span(start, end):
    return _integer(start), _integer(end, start + 1)


def _inputs(objects, windows, exclusions):
    ranges = sorted((_span(w["start"], w["end"]), _id(w["id"])) for w in windows)
    if len({name for _, name in ranges}) != len(ranges):
        raise ValueError("duplicate window ID")
    if any(a[0][1] > b[0][0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("allowed windows overlap")
    names = frozenset(name for _, name in ranges)
    specs = {}
    for obj in objects:
        name = _id(obj["id"])
        if name in specs:
            raise ValueError("duplicate object ID")
        allowed = obj.get("windows", names)
        if isinstance(allowed, str):
            raise ValueError("object windows must be a collection of IDs")
        allowed = frozenset(map(_id, allowed))
        if not allowed <= names:
            raise ValueError(f"unknown allowed window for {name}")
        specs[name] = (_integer(obj["size"], 1), _integer(obj["alignment"], 1),
                       _integer(obj["guard_before"]), _integer(obj["guard_after"]), allowed)
    return specs, ranges, sorted(_span(lo, hi) for lo, hi in exclusions)


def _check(specs, ranges, exclusions, assignments):
    if not isinstance(assignments, Mapping) or assignments.keys() != specs.keys():
        raise ValueError("assignment IDs differ from requested IDs")
    occupied = []
    for name, (size, align, before, after, allowed) in specs.items():
        payload = _integer(assignments[name])
        lo, hi = payload - before, payload + size + after
        if payload % align:
            raise ValueError(f"{name} is misaligned")
        if not any(w in allowed and start <= lo < hi <= end for (start, end), w in ranges):
            raise ValueError(f"{name} crosses or lies outside its allowed windows")
        if any(lo < end and start < hi for start, end in exclusions):
            raise ValueError(f"{name} intersects an exclusion")
        occupied.append((lo, hi, name))
    occupied.sort()
    for left, right in zip(occupied, occupied[1:]):
        if left[1] > right[0]:
            raise ValueError(f"{left[2]} intersects {right[2]}")


def validate(objects, windows, exclusions, assignments):
    """Raise ValueError if any requested payload or guard violates the input."""
    _check(*_inputs(objects, windows, exclusions), assignments)


def _gaps(ranges, exclusions):
    for (lo, hi), name in ranges:
        for start, end in exclusions:
            if end <= lo:
                continue
            if start >= hi:
                break
            if start > lo:
                yield lo, start, name
            lo = max(lo, end)
            if lo >= hi:
                break
        if lo < hi:
            yield lo, hi, name


def pack(objects, windows, exclusions, *, max_states=50_000):
    """Return object IDs mapped to absolute payload byte addresses.

    Windows and exclusions are half-open. Guards reserve actual bytes before
    and after the aligned payload. Each object must fit inside one window.
    Every supplied object is placed, or a typed failure is raised.
    """
    _integer(max_states, 1)
    specs, ranges, excluded = _inputs(objects, windows, exclusions)
    gaps = tuple(_gaps(ranges, excluded))
    groups = defaultdict(list)
    for name, spec in specs.items():
        groups[spec].append(name)
    shapes = tuple(sorted(groups, key=lambda s: (len(s[4]), -(s[0]+s[2]+s[3]), -s[1])))
    names = tuple(groups[spec] for spec in shapes)
    counts = tuple(map(len, names))
    ends = tuple(hi for _, hi, _ in gaps)
    initial = counts, tuple(lo for lo, _, _ in gaps)

    def options(state):
        remaining, cursors = state
        footprint = sum(n * (size + before + after)
                        for n, (size, _, before, after, _) in zip(remaining, shapes))
        if footprint > sum(hi - lo for hi, lo in zip(ends, cursors)):
            return
        choices = []
        for i, (n, (size, align, before, after, allowed)) in enumerate(zip(remaining, shapes)):
            if not n:
                continue
            fits = []
            for j, (cursor, (_, hi, window)) in enumerate(zip(cursors, gaps)):
                if window not in allowed:
                    continue
                payload = ((cursor + before + align - 1) // align) * align
                end = payload + size + after
                if end <= hi:
                    fits.append((hi - end, j, payload, end))
            if not fits:
                return
            choices.append((len(fits), i, sorted(fits)))
        # Try constrained shapes first, then the tightest gap. Backtrack over
        # both shape order and gap choice, since alignment can change the fit.
        for _, i, fits in sorted(choices):
            n = remaining[i]
            next_counts = remaining[:i] + (n - 1,) + remaining[i+1:]
            for _, j, payload, end in fits:
                yield ((next_counts, cursors[:j] + (end,) + cursors[j+1:]),
                       names[i][counts[i] - n], payload)

    seen = {initial}
    placement = {}
    # Every feasible arrangement has an equivalent one left-justified in
    # each gap in its original relative order. Enumerate those orders only.
    stack = [(initial, iter(options(initial)), None)]
    while stack:
        state, candidates, prior = stack[-1]
        if not any(state[0]):
            _check(specs, ranges, excluded, placement)
            return {name: placement[name] for name in specs}
        choice = next(candidates, None)
        if choice is None:
            stack.pop()
            if prior is not None:
                del placement[prior]
            continue
        next_state, name, payload = choice
        if next_state in seen:
            continue
        if len(seen) >= max_states:
            raise SearchLimit(f"no placement within {max_states} search states")
        seen.add(next_state)
        placement[name] = payload
        stack.append((next_state, iter(options(next_state)), name))
    raise NoPlacement("objects do not fit the supplied physical windows")


# Codex GPT-6.2 Sol · 01a2bfff-4f15-7981-bd5b-7fcc6dfe70c3 · trial-r79
