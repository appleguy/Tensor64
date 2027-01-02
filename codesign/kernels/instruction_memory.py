"""Fewest load microseconds for a known order of RSP programs: which stay in the 4 KB of instruction memory, and which one leaves.

Exact for the order given: every set of programs that fits is a state. Each program keeps one address for good if places()
finds one for it; otherwise the answer is only a lower bound and says so.
"""
from itertools import combinations, groupby


def least_loads(order, size, load_us, room=4096, start=()):
    """(us, [(position in order, program loaded, programs that left)], sets held). start: programs already there."""
    if any(size[name] > room for name in order):
        raise ValueError("a program is larger than instruction memory")
    steps = [(name, next(rows)[0]) for name, rows in groupby(enumerate(order), key=lambda row: row[1])]
    states = {frozenset(start): (0., None)}
    for name, at in steps:
        found = {}
        for held, (us, path) in states.items():
            if name in held:
                options = [(held, us, path)]
            else:
                options, free = [], room - sum(size[other] for other in held) - size[name]
                for count in range(len(held) + 1):
                    for out in combinations(sorted(held), count):
                        # Nothing leaves without need: with one program fewer out it would not fit.
                        gain = [size[other] for other in out]
                        if free + sum(gain) >= 0 and all(free + sum(gain) - one < 0 for one in gain):
                            options.append((held - set(out) | {name}, us + load_us[name], (at, name, out, path)))
            for held_now, cost, way in options:
                if held_now not in found or cost < found[held_now][0]:
                    found[held_now] = cost, way
        states = found
    us, path = min(states.values(), key=lambda row: row[0])
    loads = []
    while path:
        at, name, out, path = path
        loads.append((at, name, out))
    loads.reverse()
    held, sets = set(start), {frozenset(start)}
    for _, name, out in loads:
        held = held - set(out) | {name}
        sets.add(frozenset(held))
    return us, loads, sets


def places(sets, size, room=4096, align=8):
    """{program: address}, one address for good, so that no two programs of a set overlap. None if there is no such placing."""
    names = sorted({name for held in sets for name in held}, key=lambda name: -size[name])
    meets = {name: {other for held in sets if name in held for other in held if other != name} for name in names}

    def put(index, at):
        if index == len(names):
            return dict(at)
        name = names[index]
        for spot in sorted({0, *(at[other] + size[other] for other in at if other in meets[name]),
                            *(room - size[name],), *(at[other] - size[name] for other in at if other in meets[name])}):
            if spot < 0 or spot % align or spot + size[name] > room:
                continue
            if all(spot + size[name] <= at[other] or at[other] + size[other] <= spot for other in at if other in meets[name]):
                done = put(index + 1, {**at, name: spot})
                if done:
                    return done
        return None
    return put(0, {})
