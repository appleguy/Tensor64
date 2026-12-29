"""Resolve safe-point implementations before Tick prices the complete guest.

An option is a sequence of linked pages and its compute cost in CP0 ticks.
The adapter supplies only equivalent implementations. A page can implement
several operations. Only already-linked groupings are executable. Windows
are independent, and every program starts cold as in joint_homes.page_actions.
"""
from dataclasses import replace
from .joint_homes import Program, page_actions


def choose_program(name, windows, pages, requests, *, prepaid=False):
    """Minimize serialized loads + compute exactly for this linked layout.

    No transport overlap credit here. Pass the resulting Program for each
    link to joint_homes.select to compare full timed schedules. None means
    the wave already supplies the same compute price for every option.
    """
    # Inclusive per-call calibration already contains the page loads.
    base = Program(name, tuple(windows), tuple(pages), ())
    slots = {w.name: i for i, w in enumerate(base.windows)}
    slot = {p.name: slots[p.window] for p in base.pages}
    # Use the same measured halted-load calibration as the guest planner.
    cold = replace(base, uses=(tuple(slot),))
    price = {r["id"]: 0 if prepaid else r["ticks"] for r in page_actions(cold)}
    frontier = {(None,) * len(slots): (0, 0)}
    history = []
    explicit = None
    for choices in requests:
        edges = {}
        for sequence, ticks in choices:
            sequence = tuple(sequence)
            if any(p not in slot for p in sequence):
                raise ValueError("unlinked implementation")
            if ticks is not None and (type(ticks) is not int or ticks <= 0):
                raise ValueError("invalid compute ticks")
            if explicit is None:
                explicit = ticks is not None
            if explicit != (ticks is not None):
                raise ValueError("mixed base and replacement prices")
            for before, (cost, loads) in frontier.items():
                after = list(before)
                total, count = cost + (ticks or 0), loads
                for p in sequence:
                    index = slot[p]
                    if after[index] != p:
                        total += price[p]
                        count += 1
                        after[index] = p
                key = tuple(after)
                score = total, count
                if key not in edges or score < edges[key][0]:
                    edges[key] = score, before, sequence, ticks
        if not edges:
            raise ValueError("no linked implementation for request")
        history.append(edges)
        frontier = {state: edge[0] for state, edge in edges.items()}

    state = min(frontier, key=frontier.get)
    expected = frontier[state]
    uses, compute = [], []
    for edges in reversed(history):
        _, state, sequence, ticks = edges[state]
        uses.append(sequence)
        if explicit:
            compute.append(ticks)
    chosen = replace(base, uses=tuple(reversed(uses)), compute=tuple(reversed(compute)))
    events = page_actions(chosen)
    actual = sum(chosen.compute) + (0 if prepaid else sum(e["ticks"] for e in events)), sum(e["load"] for e in events)
    if expected != actual:
        raise ValueError("IMEM action replay mismatch")
    return chosen


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
