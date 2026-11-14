"""Opt-in G3 ring-PI issue fences from the actual interrupt-chain poll points.

Firmware: x5v6_ring_sched.h:ring_pass_start retires the *previous* pass
at the next pass start, then x5v6_main.c:chain_pass_start polls the PI
chain.  A shared-down RSP completion alone does not make the recycled
slot issuable.  Token-entry load 2 must also follow the input handoff:
the first two loads may be prefetched, but the physical PI window has
load 2 issuing after token entry, with pass 0 beginning while it runs.

These are causal dependencies, not durations or fitted per-KV delays.
They intentionally leave PI/SP arbitration and omitted CPU work open.
"""
from __future__ import annotations

import re
from dataclasses import replace

from codesign.tick_e2e.event_ir import Graph


_LOAD = re.compile(r"t(\d+)\.load(\d\d)\.shared")


def pi_poll_fences(graph: Graph, *, input_before_load2: bool = True,
                   next_pass_poll: bool = True) -> Graph:
    """Return an opt-in G3 graph with physical poll/entry ordering.

    Each recycled shared load k>=3 overwrites k-3.  That occupant's last
    consumer is pass 4*(group)+2+layer; the firmware retires its slot
    only at the following pass's chain_pass_start, not at shared_down.
    The token-entry load 2 is not allowed to overtake input handoff.
    """
    if type(input_before_load2) is not bool or type(next_pass_poll) is not bool:
        raise TypeError("PI issue options must be booleans")
    ids = {e.id for e in graph.events}
    transformed = []
    for event in graph.events:
        m = _LOAD.fullmatch(event.id)
        deps = list(event.prerequisites)
        if m:
            token, load = map(int, m.groups())
            if input_before_load2 and token > 0 and load == 2:
                deps.append(f"t{token}.token.input_decode")
            if next_pass_poll and load >= 3:
                prior_load = load - 3
                last = 4 * (prior_load // 2) + 2 + prior_load % 2
                deps.append(f"t{token}.pass{last + 1:02d}.ready")
            for dep in deps:
                if dep not in ids:
                    raise ValueError(f"PI issue fence not in G3 graph: {dep}")
        transformed.append(replace(event, prerequisites=tuple(dict.fromkeys(deps))))
    return replace(graph, events=tuple(transformed))
