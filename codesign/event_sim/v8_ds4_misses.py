"""Rank DS4 misses and replay exact decode fills into unused cart spans."""
import argparse
from collections import Counter, OrderedDict, defaultdict
from itertools import groupby
import json
from pathlib import Path

from .v8_ds4_placement import APERTURE, CART_BASE, PAGE, SECTOR, file_slices, two_page
from .v8_packed_residency import geometry, replay


def q4_variant(schedule, *, tied, down):
    """Contract extents in place to model sector-aligned replacement layouts."""
    requests = []
    for request in schedule["requests"]:
        extent = request["extent"]
        converted = extent["format"] == "v6c-q6-k-slab8-be-half-v1" and (
            (tied and request["stage"] in ("embedding", "head"))
            or (down and request["stage"] == "down"))
        if converted:
            _, _, backing = geometry(request, tied, down)
            valid = extent["valid_bytes"] // 1680 * 1184
            updated = dict(extent, format="v6c-q4-k-slab8-be-half-v1",
                           valid_bytes=valid, padded_bytes=backing)
            request = dict(request, extent=updated)
            if "gather" in request:
                gather = request["gather"]
                start = extent["payload_offset"]
                offsets = [start + (offset - start) // gather["tile_bytes"] * 1184
                           for offset in gather["image_offsets"]]
                request["gather"] = dict(gather, image_offsets=offsets, tile_bytes=1184)
        requests.append(request)
    return dict(schedule, requests=requests)


def byte_reduction_sensitivity(schedule):
    # TBLP observed first idle at 27,498 Count for 28,416 B.
    pi_hz = 46875000
    pi_budget = 28416 * pi_hz * 1.2 / 27498
    cases = {}
    for label, tied, down in (("selected", False, False), ("tied_q4", True, False),
                              ("down_q4", False, True), ("tied_and_down_q4", True, True)):
        variant = q4_variant(schedule, tied=tied, down=down)
        windows = decode_windows(variant)
        traffic = two_page(variant)
        pi = {phase: dict(bytes=tally["pi_bytes"],
                          service_s=tally["pi_bytes"] * 27498 / (28416 * pi_hz),
                          over_budget_bytes=max(0, tally["pi_bytes"] - int(pi_budget)))
              for phase, tally in traffic.items() if phase.startswith("decode")}
        cases[label] = dict(windows=windows, per_decision_pi=pi)
    return dict(pi_budget_bytes=int(pi_budget), pi_rate_bytes_per_s=pi_budget / 1.2,
                cases=cases)


def static_expert_oracle(schedule, slots):
    """Diagnostic only: rank entire experts by future decode traffic."""
    prior = set()
    future = defaultdict(Counter)
    for request in schedule["requests"]:
        if request["stage"] not in ("gate", "up", "down"):
            continue
        expert = request["layer"], request["expert"]
        phase = request["phase"]
        if phase == "prefill":
            prior.add(expert)
        else:
            future[expert][phase] += request["extent"]["padded_bytes"]
    demand = Counter()
    for phases in future.values():
        demand.update(phases)
    result = {}
    for name, candidates in (("prefill_eligible", prior & future.keys()), ("all_initially_eligible", future)):
        ranked = sorted(candidates, key=lambda expert: (-sum(future[expert].values()), expert))[:slots]
        hits = Counter()
        for expert in ranked:
            hits.update(future[expert])
        result[name] = dict(eligible_requested_experts=len(candidates), selected=ranked,
                            hit_bytes=dict(hits), total_hit_bytes=sum(hits.values()),
                            expert_access_hits=sum(len(future[expert]) for expert in ranked),
                            phase_sd_bytes={phase: count - hits[phase] for phase, count in demand.items()},
                            decode_sd_bytes=sum(demand.values()) - sum(hits.values()))
    return result


def causal_decode_replacement(schedule, initial_slots, prefill_decisions):
    """Replay whole-expert demand fills after the prior expert's final use."""
    def visit(request):
        return request["phase"], (request["layer"], request["expert"])

    expert_reads = (r for r in schedule["requests"] if r["stage"] in ("gate", "up", "down"))
    visits = [(key, sum(r["extent"]["padded_bytes"] for r in rows))
              for key, rows in groupby(expert_reads, key=visit)]
    if len(visits) != len({key for key, _ in visits}):
        raise ValueError("expert reads interleave across leases")

    counts = Counter({(slot["layer"], slot["expert"]): slot["count"] for slot in initial_slots})
    initial = sorted(initial_slots, key=lambda slot: (slot["layer"], slot["latest_row"], slot["expert"]))
    residents = OrderedDict(((slot["layer"], slot["expert"]), None) for slot in initial)
    capacity = len(residents)
    if not capacity:
        raise ValueError("decode replacement requires warm expert slots")

    result = {}
    for policy in ("recent", "frequency"):
        live = residents.copy()
        frequency = counts.copy()
        previously_resident = set(live)
        totals = defaultdict(Counter)
        events = []
        for (phase, key), cost in visits:
            if phase == "prefill":
                continue
            stats = totals[phase]
            frequency[key] += 1
            if key in live:
                live.move_to_end(key)
                stats["hit_expert_bytes"] += cost
                stats["hit_experts"] += 1
                continue
            stats["miss_expert_bytes"] += cost
            victim = next(iter(live)) if policy == "recent" else min(live, key=frequency.__getitem__)
            if policy == "frequency" and frequency[key] < frequency[victim]:
                stats["bypass_bytes"] += cost
                continue
            del live[victim]
            live[key] = None
            stats["fill_bytes"] += cost
            if key in previously_resident:
                stats["refill_bytes"] += cost
            previously_resident.add(key)
            events.append(dict(phase=phase, expert=key, victim=victim, bytes=cost))

        for phase, stats in totals.items():
            base = prefill_decisions[phase]
            dense_misses = base["sd_sector_bytes"] - base["expert_sector_bytes"] + base["expert_hit_sector_bytes"]
            stats["sd_bytes"] = stats["miss_expert_bytes"] + dense_misses
            if stats["hit_expert_bytes"] + stats["miss_expert_bytes"] != base["expert_sector_bytes"]:
                raise ValueError("decode demand differs from static replay")
        result[policy] = dict(decisions=dict(totals), evictions=events,
                              decode_sd_bytes=sum(tally["sd_bytes"] for tally in totals.values()))
    return result


def natural_combined_replay(schedule, retained_head_bands, solve_joint=False):
    variant = q4_variant(schedule, tied=True, down=True)
    causal = replay(variant, policy="count")
    decisions = causal["decisions"]
    head = [request["extent"] for request in variant["requests"]
            if request["phase"] == "prefill" and request["stage"] == "head"]
    if not 0 <= retained_head_bands <= len(head):
        raise ValueError("retained head bands exceed prefill head coverage")
    retained = head[:retained_head_bands]
    payload = sum(extent["valid_bytes"] for extent in retained)
    later = {phase: tally for phase, tally in decisions.items() if phase.startswith("decode")}
    residency_cases = {}
    changing = {}
    for policy in ("count", "recent"):
        for layout, bands, reclaim in (
                ("cart_only", (), False),
                ("duplicate_head", [extent["id"] for extent in retained], False),
                ("reclaim_cart_head", [extent["id"] for extent in retained], True),
                ("joint_reclaim_cart_head", [extent["id"] for extent in retained], True)):
            trial = replay(variant, policy=policy, rdram_head=bands, reclaim_head_cart=reclaim,
                           joint_expert_slots=layout == "joint_reclaim_cart_head", solve_joint=solve_joint)
            residency_cases[f"{policy}_{layout}"] = dict(
                expert_slots=trial["expert_slots"], dense_backing_bytes=trial["dense_backing_bytes"],
                decisions=trial["decisions"], joint_slot_bands=trial["joint_slot_bands"],
                joint_optimal=trial["joint_optimal"], joint_dense_bands=trial["joint_dense_bands"],
                decode_sd_bytes=sum(trial["decisions"][phase]["sd_sector_bytes"] for phase in later))
            if policy == "count" and layout in ("reclaim_cart_head", "joint_reclaim_cart_head"):
                initial = {(e["layer"], e["expert"]): e for e in trial["admissions"]}
                changing[layout] = causal_decode_replacement(
                    variant, [initial[slot["layer"], slot["expert"]] for slot in trial["final_slots"]],
                    trial["decisions"])
    return dict(
        changing_causal=changing,
        working_layout="sector-rounded model; no published packed image assumed",
        all_prompt_rows=schedule.get("all_prompt_rows", False),
        request_count=len(variant["requests"]), expert_slots=causal["expert_slots"],
        causal=decisions, two_page=two_page(variant), windows=decode_windows(variant),
        causal_decode_sd_total=sum(tally["sd_sector_bytes"] for tally in later.values()),
        residency_cases=residency_cases,
        static_oracle={layout: static_expert_oracle(variant, residency_cases[f"count_{layout}"]["expert_slots"])
                       for layout in ("reclaim_cart_head", "joint_reclaim_cart_head")},
        reserved_head_rdram=dict(
            bands=len(retained), payload_bytes=payload, initial_fill_already_in_prefill=True,
            initial_backing_bytes=sum(extent["padded_bytes"] for extent in retained),
            incremental_prefill_sd_bytes=0, incremental_prefill_pi_bytes=0,
            later_pi_bytes={phase: tally["pi_valid_bytes"] - payload for phase, tally in later.items()}),
    )


def union_bytes(intervals):
    total = end = 0
    for lo, hi in sorted(intervals):
        if hi > end:
            total += hi - max(lo, end)
            end = hi
    return total


def decode_windows(schedule, budget=23922000):
    """Lower bound on SD reads with arbitrary entry contents and perfect placement."""
    phases = [phase for phase in schedule["phases"] if phase.startswith("decode")]
    phases.sort(key=lambda phase: int(phase.removeprefix("decode")))
    phase_ranges = defaultdict(set)
    for request in schedule["requests"]:
        if request["phase"] in phases:
            for span in file_slices(request):
                start = span["file_sector"] * SECTOR
                valid = start + span["pi_offset"]
                phase_ranges[request["phase"]].add((
                    (start, start + span["sectors"] * SECTOR),
                    (valid, valid + span["pi_bytes"]),
                ))

    aperture = APERTURE[1] - APERTURE[0]
    capacities = dict(two_scratch_pages=aperture - 2 * PAGE, full_aperture=aperture)
    windows = []
    for first in range(len(phases)):
        spans = set()
        for last in range(first, len(phases)):
            spans.update(phase_ranges[phases[last]])
            target = (last - first + 1) * budget
            backing = union_bytes(backing for backing, _ in spans)
            valid = union_bytes(valid for _, valid in spans)
            windows.append(dict(first=phases[first], last=phases[last], budget_bytes=target,
                                backing_union_bytes=backing, valid_union_bytes=valid,
                                backing_floor_bytes={k: max(0, backing - v) for k, v in capacities.items()},
                                valid_floor_bytes={k: max(0, valid - v) for k, v in capacities.items()},
                                backing_entry_bytes_needed=max(0, backing - target),
                                valid_entry_bytes_needed=max(0, valid - target)))
    return dict(entry_cart_bytes=capacities, entry_rdram_weight_bytes=0, windows=windows)


def unused_spans(plan):
    active = {(slot["layer"], slot["expert"]) for slot in plan["final_slots"]}
    blocked = list(plan["ranges"]["exclusions"])
    blocked.extend(slot["reserved"] for slot in plan["scratch"])
    for pin in plan["pins"]:
        if pin["owner"] == "dense" or (pin["layer"], pin["expert"]) in active:
            start = pin["cart_offset"]
            blocked.append((start, start + pin["backing_bytes"]))
    blocked.sort(key=lambda interval: interval[0])
    allowed = sorted(plan["ranges"]["cart_offsets"])
    if any(first[1] > second[0] for first, second in zip(allowed, allowed[1:])):
        raise ValueError("cart intervals overlap")

    for page in range(*APERTURE, PAGE):
        for lo, hi in allowed:
            start = (max(lo, page) + SECTOR - 1) // SECTOR * SECTOR
            end = min(hi, page + PAGE) // SECTOR * SECTOR
            for left, right in blocked:
                if right <= start:
                    continue
                if left >= end:
                    break
                aligned_left = left // SECTOR * SECTOR
                if aligned_left > start:
                    yield start, aligned_left - start
                start = (right + SECTOR - 1) // SECTOR * SECTOR
            if start < end:
                yield start, end - start


def analyze(plan):
    holes = list(unused_spans(plan))
    free_bytes = sum(size for _, size in holes)
    parked = {}
    hits = []
    misses = defaultdict(Counter)
    reuse = defaultdict(Counter)
    savings = Counter()
    for request in plan["requests"]:
        phase, stage = request["phase"], request["stage"]
        size = request["sd_bytes"]
        if not size:
            continue
        misses[phase][stage] += size
        expert = request["expert"]
        if phase == "prefill" or expert is None or request["source"] != "scratch_miss":
            continue
        reuse[request["layer"], expert][phase] += size
        band = request["band_id"]
        if band in parked:
            fill = parked[band]
            savings[phase] += size
            hits.append(dict(op_id=request["op_id"], band_id=band, phase=phase, sd_avoided=size,
                             cart_offset=fill["cart_offset"], pi_address=fill["pi_address"],
                             after=fill["publish_after"]))
            continue

        fitting = ((length, index, start) for index, (start, length) in enumerate(holes)
                   if length >= size)
        slot = min(fitting, default=None)
        if slot is None:
            continue
        length, index, start = slot
        holes[index] = start + size, length - size
        part, = request["spans"]
        parked[band] = dict(band_id=band, op_id=request["op_id"], phase=phase,
                            file_sector=part["file_sector"], sectors=part["sectors"],
                            cart_offset=start, pi_address=CART_BASE + start + part["pi_offset"],
                            pi_bytes=part["pi_bytes"], publish_after=request["op_id"] + ".pi_join")

    return dict(remaining_sd_by_tensor=dict(misses), unused_bytes_before_decode=free_bytes,
                reuse=[dict(layer=layer, expert=expert, phases=dict(phases), bytes=sum(phases.values()))
                       for (layer, expert), phases in sorted(
                           reuse.items(), key=lambda item: (-len(item[1]), -sum(item[1].values()), item[0]))],
                fill_on_miss=list(parked.values()), hits=hits, saved_sd_bytes=dict(savings),
                new_sd_bytes={phase: tally["sd_bytes"] - savings[phase]
                              for phase, tally in plan["traffic"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, nargs="?")
    parser.add_argument("--window-schedule", type=Path)
    parser.add_argument("--natural-schedule", type=Path)
    parser.add_argument("--retain-head-bands", type=int, default=0)
    parser.add_argument("--solve-joint-pages", action="store_true")
    args = parser.parse_args()
    if args.natural_schedule:
        schedule = json.loads(args.natural_schedule.read_text())
        print(json.dumps(natural_combined_replay(schedule, args.retain_head_bands,
                                                 solve_joint=args.solve_joint_pages), indent=2))
        return
    if not args.plan:
        parser.error("provide a plan or --natural-schedule")
    result = analyze(json.loads(args.plan.read_text()))
    if args.window_schedule:
        schedule = json.loads(args.window_schedule.read_text())
        result["decode_window_bound"] = decode_windows(schedule)
        result["byte_reduction_sensitivity"] = byte_reduction_sensitivity(schedule)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
