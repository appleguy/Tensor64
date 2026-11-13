#!/usr/bin/env python3
"""Research-only Tick gate-move probe; imports existing lever9 policy and replay.

No generated C, ROM, PI device, or production scheduler is modified.  The graph
moves the old tail generation-release dependency from prefix DMA to tail DMA.
"""
from dataclasses import replace
import json
from pathlib import Path
import re

from codesign.binding_chain_750.lever9 import price_schedule as price
from codesign.tick_e2e.event_ir import Graph

HERE = Path(__file__).resolve().parent
ORIGINAL_POLICY = price.split_front_policy


def tail_gate_at_tail(graph: Graph, shared_slots: int = 4) -> Graph:
    original = ORIGINAL_POLICY(graph, shared_slots)
    events = []
    moved_prefix = moved_tail = 0
    pattern = re.compile(r"t(\d+)\.load(\d+)\.(prefix|tail)$")
    for event in original.events:
        m = pattern.fullmatch(event.id)
        if m:
            absolute = 10 * int(m[1]) + int(m[2])
            if absolute >= 4:
                old = absolute - 4
                token, load = divmod(old, 10)
                pass_id = 4 * (load // 2) + 2 + load % 2
                release = f"t{token}.p{pass_id:02d}.shared_retired"
                if m[3] == "prefix":
                    if release not in event.prerequisites:
                        raise AssertionError(f"missing original tail gate: {event.id}")
                    event = replace(event, prerequisites=tuple(
                        d for d in event.prerequisites if d != release))
                    moved_prefix += 1
                else:
                    if release in event.prerequisites:
                        raise AssertionError(f"already gated: {event.id}")
                    event = replace(event, prerequisites=event.prerequisites + (release,))
                    moved_tail += 1
        events.append(event)
    if (moved_prefix, moved_tail) != (56, 56):
        raise AssertionError(f"moved gates {(moved_prefix, moved_tail)} != (56,56)")
    return Graph(tuple(events), original.leases, complete=False,
                 omissions=original.omissions + (
                     "research-only: old tail release now gates tail PI, not prefix PI",
                 ))


def main():
    original = price.split_front_policy
    try:
        price.split_front_policy = tail_gate_at_tail
        item = price.scenario(4, 3, 6, price.EVIDENCE, split=True)
    finally:
        price.split_front_policy = original
    item["prefix_and_tail_must_both_be_free_before_issue"] = False
    item["research_only"] = "tail gate moved to tail phase; guest code untouched"
    item["projected_peak_with_368_linked_bytes"] = item["memory"]["projected_peak_bytes"] + 368
    out = HERE / "TAIL_GATE_REPLAY.json"
    out.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(file=str(out), cadence_ms=item["mean_last_three_cadence_ms"],
                          late3_ms=item["cadence_ms"][-3:],
                          last3_fifo_gap_ms=item["pi"]["mean_last_three_fifo_gap_ms"],
                          projected_peak=item["projected_peak_with_368_linked_bytes"],
                          certified=False)), flush=True)


if __name__ == "__main__":
    main()
