"""Causal prefill-only expert retention for the selected packed V8 b18 schedule."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from .v8_native_residency import MIB, PAGE, pin_map, rounded
from .v8_packed_schedule import SECTOR

EXPERT = {"gate", "up", "down"}


def geometry(request, q4_head, q4_down=False):
    e = request["extent"]
    tied = request["stage"] in {"embedding", "head"}
    converted = (q4_head and tied) or (
        q4_down and request["stage"] == "down"
        and e["format"] == "v6c-q6-k-slab8-be-half-v1"
    )
    if converted:
        valid = e["valid_bytes"] // 1680 * 1184
        backing = rounded(valid, SECTOR)
    else:
        valid, backing = e["valid_bytes"], e["padded_bytes"]
    if "gather" not in request:
        return valid, backing, backing
    g = request["gather"]
    tile = 1184 if q4_head else g["tile_bytes"]
    offsets = [(at-e["payload_offset"])//g["tile_bytes"]*tile for at in g["image_offsets"]]
    sectors = {
        s for at in offsets for s in range(at//SECTOR, (at+tile-1)//SECTOR+1)
    }
    return len(offsets)*tile, len(sectors)*SECTOR, backing


def replay(schedule, *, policy, ranks=4, prefill_ranks=4, q4_head=False,
           q4_down=False, capacity=48*MIB):
    """Place whole bands. Admit a fresh expert only at its prefill router."""
    if policy not in {"none", "count", "recent"} or {ranks, prefill_ranks} - {2, 3, 4}:
        raise ValueError("unknown packed residency scenario")
    phases = tuple(schedule["phases"])
    history = dict(zip(phases, schedule["native_routes"], strict=True))
    scores = {}
    for phase, groups in history.items():
        limit = prefill_ranks if phase == "prefill" else ranks
        for layer in range(12):
            chosen = groups[layer::12]
            if layer == 11:
                chosen = chosen[-1:]
            score = {}
            for row, order in enumerate(chosen):
                for expert in order[:limit]:
                    score[expert] = (score.get(expert, (0, 0))[0]+1, row)
            scores[phase, layer] = score

    rows = []
    dense = {}
    bundles = defaultdict(dict)
    for request in schedule["requests"]:
        phase, stage, layer, expert = (request[k] if k in request else None
                                       for k in ("phase", "stage", "layer", "expert"))
        key = layer, expert
        if stage in EXPERT and expert not in scores[phase, layer]:
            continue
        valid, sector, backing = geometry(request, q4_head, q4_down)
        # A hypothetical format keeps the baseline identity, using virtual
        # cart placement only. It does not reuse baseline LBAs for reads.
        span = SimpleNamespace(file_sector=request["extent"]["offset"]//SECTOR,
                               sectors=backing//SECTOR)
        band = span.file_sector, span.sectors
        rows.append((phase, stage, key, band, valid, sector))
        if stage not in EXPERT:
            dense[band] = span
        elif phase == "prefill":
            bundles[key][band] = span

    start = 2*PAGE
    dense_map, dense_end = pin_map(sorted(dense.values(), key=lambda e: -e.sectors),
                                   start, capacity, contained=True)
    if len(dense_map) != len(dense):
        raise ValueError("dense pins exceed packed cart grant")
    expert_base = rounded(dense_end, PAGE)
    packing = {key: pin_map(sorted(spans.values(), key=lambda e: -e.sectors),
                            0, capacity, contained=True)
               for key, spans in bundles.items()}
    slot = max(rounded(end, PAGE) for _, end in packing.values())
    slots, slack = divmod(capacity-expert_base, slot)
    if policy == "none":
        slots, slack = 0, capacity-expert_base

    live = {}
    ready_dense = set()
    ready_experts = set()
    events = []
    totals = defaultdict(Counter)
    previous = None
    for phase, stage, key, band, valid, sector in rows:
        if stage in EXPERT and phase == "prefill" and key != previous and slots:
            layer, expert = key
            count, last = scores[phase, layer][expert]
            score = (count, last) if policy == "count" else (layer, last)
            if len(live) < slots:
                address, victim = expert_base+len(live)*slot, None
            else:
                victim = min(live, key=lambda k: live[k][0])
                if score <= live[victim][0]:
                    victim = None
                    address = None
                else:
                    _, address = live.pop(victim)
                    ready_experts.difference_update(packing[victim][0])
            if address is not None:
                live[key] = score, address
                events.append(dict(layer=layer, expert=expert, victim=victim, address=address,
                                   count=count, latest_row=last))
            previous = key

        hit = band in (ready_experts if stage in EXPERT else ready_dense)
        stats = totals[phase]
        stats["pi_valid_bytes"] += valid
        stats["uncached_sector_bytes"] += sector
        stats["hit_sector_bytes"] += sector if hit else 0
        stats["sd_sector_bytes"] += 0 if hit else sector
        stats["expert_sector_bytes"] += sector if stage in EXPERT else 0
        stats["expert_hit_sector_bytes"] += sector if stage in EXPERT and hit else 0
        # Retire the synchronous consumer before granting its backing to an
        # eviction. A tile gather cannot publish an entire embedding band.
        if stage in EXPERT and key in live:
            ready_experts.add(band)
        elif stage not in EXPERT and stage != "embedding":
            ready_dense.add(band)

    for stats in totals.values():
        stats["byte_hit_fraction"] = stats["hit_sector_bytes"]/stats["uncached_sector_bytes"]
    return dict(policy=policy, ranks=ranks, prefill_ranks=prefill_ranks,
                hypothetical_q4_head=q4_head, hypothetical_q4_down=q4_down,
                capacity=capacity,
                scratch=2*PAGE, dense_backing_bytes=sum(n*SECTOR for _, n in dense),
                dense_end=dense_end, expert_base=expert_base, expert_slot_bytes=slot,
                expert_slots=slots, slack_bytes=slack, admissions=events,
                final_slots=[dict(layer=k[0], expert=k[1], address=v[1]) for k,v in live.items()],
                decisions=dict(totals))


def evaluate(schedule):
    return {
        "dense_only": replay(schedule, policy="none"),
        "prefill_count": replay(schedule, policy="count"),
        "prefill_recency": replay(schedule, policy="recent"),
        "top3_count": replay(schedule, policy="count", ranks=3, prefill_ranks=3),
        "top3_decode_only": replay(schedule, policy="count", ranks=3),
        "top2_decode_only": replay(schedule, policy="count", ranks=2),
        "q4_head_count": replay(schedule, policy="count", q4_head=True),
        "q4_head_down_count": replay(schedule, policy="count", q4_head=True, q4_down=True),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(json.loads(args.schedule.read_text())), indent=2))
