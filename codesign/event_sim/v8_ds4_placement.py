"""Export a conditional DS4 cart map and staged replay for packed b18."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

from .v8_native_residency import MIB, PAGE
from .v8_packed_residency import EXPERT, SECTOR, replay
from .v8_packed_staged_plan import export_staged_plan

CART_BASE = 0x10000000
APERTURE = (8 * MIB, 56 * MIB)
SCRATCH = 32 * MIB
GUARD = SECTOR
RAM_STRIDE = 73856
RAM_GUARD = 64
ROW_SHIFT = 11
TBLQ_PI_SLOWDOWN = 0.592 / 0.557 - 1


def cart_offset(relative):
    """Rotate logical pages so the first two use the existing scratch offsets."""
    return APERTURE[0] + (relative + SCRATCH - APERTURE[0]) % (48 * MIB)


def fits(start, size, allowed, excluded):
    end = start + size
    return (any(lo <= start < end <= hi for lo, hi in allowed)
            and not any(start < hi and lo < end for lo, hi in excluded))


def file_slices(request):
    extent = request["extent"]
    if "gather" in request:
        starts = request["gather"]["image_offsets"]
        size = request["gather"]["tile_bytes"]
        ranges = [(start, size) for start in starts]
    else:
        start = extent["payload_offset"]
        length = extent["valid_bytes"]
        offset = extent["offset"]
        return [dict(file_sector=offset // SECTOR, sectors=extent["padded_bytes"] // SECTOR,
                     pi_offset=start - offset, pi_bytes=length)]
    return [dict(file_sector=start // SECTOR, sectors=(start % SECTOR + size + SECTOR - 1) // SECTOR,
                 pi_offset=start % SECTOR, pi_bytes=size) for start, size in ranges]


def sdram_range(offset, n):
    """Image C physical bank/row identifier, separate from allocation pages."""
    last = offset + n - 1
    return dict(first_page=offset // PAGE, last_page=last // PAGE,
                first_bank_row=offset >> ROW_SHIFT, last_bank_row=last >> ROW_SHIFT)


def row_transitions(requests):
    """Count stream-order changes; concurrency and refresh may change actual activations."""
    counts = defaultdict(lambda: dict(sd=0, pi=0))
    last = {}
    for request in requests:
        for span in request["spans"]:
            for rail in ("sd", "pi"):
                tags = span[rail + "_sdram"]
                if tags is None:
                    continue
                first, end = tags["first_bank_row"], tags["last_bank_row"]
                counts[request["phase"]][rail] += end - first + int(rail in last and first != last[rail])
                last[rail] = end
    return dict(counts)


def build(schedule, *, policy, allowed, excluded):
    requests = []
    pins = {}
    totals = defaultdict(lambda: dict(sd_bytes=0, pi_bytes=0, hit_bytes=0))
    last_sd = last_pi = last_release = group_after = None
    last_group = None
    scratch_last = [None, None]
    ram_last = [None, None]
    fills = {}
    routes = dict(zip(schedule["phases"], schedule["native_routes"], strict=True))
    embedding_positions = defaultdict(int)
    scratch = [dict(owner=f"staging{i}", offset=SCRATCH + i * PAGE + GUARD,
                    capacity=PAGE - 2 * GUARD, reserved=[SCRATCH + i * PAGE, SCRATCH + (i + 1) * PAGE])
               for i in range(2)]
    for slot in scratch:
        if not fits(slot["reserved"][0], PAGE, allowed, excluded):
            raise ValueError("two guarded scratch pages must fit inside permitted ranges")

    def append(request, hit, relative, evicted):
        nonlocal last_sd, last_pi, last_release, group_after, last_group
        phase, stage = request["phase"], request["stage"]
        layer, expert = request.get("layer"), request.get("expert")
        group = (phase, layer, expert, "expert" if stage in EXPERT else stage)
        if group != last_group:
            group_after = last_release
            last_group = group
        op = f"r{len(requests) + 1}"
        ram_slot = len(requests) % 2
        entry = f"{phase}.L{layer}.E{expert}.{'route_ready' if stage in EXPERT else stage + '_ready'}"
        positions = len(schedule["prompt"]) if phase == "prefill" else 1
        if stage in EXPERT:
            ranked = list(enumerate(routes[phase][layer::12]))
            if layer == 11:
                ranked = ranked[-1:]
            consumers = [dict(position=position, rank=order.index(expert))
                         for position, order in ranked if expert in order]
            if len(consumers) != request["jobs"]:
                raise ValueError(f"route fanout mismatch for {op}")
        elif stage == "embedding":
            consumers = [dict(position=embedding_positions[phase])]
            embedding_positions[phase] += 1
        elif request["jobs"] == positions:
            consumers = [dict(position=i) for i in range(positions)]
        else:
            consumers = [dict(position=positions - 1)]
        slices = file_slices(request)
        extent = request["extent"]
        span = extent["id"]
        base = None if relative is None else cart_offset(relative)
        if base is not None:
            size = extent["padded_bytes"]
            if base % PAGE + size > PAGE or not fits(base, size, allowed, excluded):
                raise ValueError(f"resident span conflicts with aperture or exclusions: {span}")
            pins[span, base] = dict(band_id=span, cart_offset=base, pi_address=CART_BASE + base,
                                    file_sector=extent["offset"] // SECTOR,
                                    backing_bytes=size, valid_bytes=extent["valid_bytes"],
                                    owner="expert" if stage in EXPERT else "dense",
                                    layer=layer if stage in EXPERT else None, expert=expert)
        scratch_slot = None
        if base is None:
            scratch_slot = len(requests) % 2
            base = scratch[scratch_slot]["offset"]
        cursor = base
        ram_offset = 0
        for part in slices:
            offset = part["file_sector"] * SECTOR - extent["offset"]
            part["cart_offset"] = cursor if scratch_slot is not None else base + offset
            part["pi_address"] = CART_BASE + part["cart_offset"] + part["pi_offset"]
            part["sd_sdram"] = None if hit else sdram_range(part["cart_offset"], part["sectors"] * SECTOR)
            part["pi_sdram"] = sdram_range(part["cart_offset"] + part["pi_offset"], part["pi_bytes"])
            part["ram_offset"] = ram_offset
            ram_offset += part["pi_bytes"]
            cursor += part["sectors"] * SECTOR
        if scratch_slot is not None and cursor - base > scratch[scratch_slot]["capacity"]:
            raise ValueError(f"scratch overflow: {span}")

        valid = sum(part["pi_bytes"] for part in slices)
        backing = sum(part["sectors"] * SECTOR for part in slices)
        stats = totals[phase]
        stats["pi_bytes"] += valid
        stats["hit_bytes" if hit else "sd_bytes"] += backing
        sd_after = [entry, group_after, last_sd] if not hit else []
        if not hit and scratch_slot is not None:
            sd_after.append(scratch_last[scratch_slot])
        if evicted is not None:
            sd_after.append(last_pi)
        publication = fills.get((span, base)) if hit else op + ".sd_ready"
        if publication is None:
            raise ValueError(f"missing fill for {span}")
        pi_after = [entry, group_after, last_pi, ram_last[ram_slot], publication]
        requests.append(dict(op_id=op, phase=phase, stage=stage, layer=layer, expert=expert,
                             band_id=span, format=extent["format"], consumers=consumers,
                             token=request.get("token"),
                             gather_lane=request.get("gather", {}).get("lane"),
                             source="resident_hit" if hit else
                             ("scratch_miss" if scratch_slot is not None else "resident_fill"),
                             evicted=evicted, scratch_slot=scratch_slot, ram_slot=ram_slot,
                             sd_bytes=0 if hit else backing, pi_bytes=valid, spans=slices,
                             sd_issue_after=[x for x in sd_after if x],
                             pi_issue_after=[x for x in pi_after if x],
                             use_after=[op + ".pi_join"] + ([last_release] if last_release else []),
                             ram_release=op + ".release", residency_ready=op + ".pi_join"
                             if not hit and relative is not None else None))
        if not hit:
            last_sd = op + ".sd_ready"
            if relative is not None:
                fills[span, base] = op + ".pi_join"
        last_pi = op + ".pi_join"
        last_release = op + ".release"
        ram_last[ram_slot] = last_release
        if scratch_slot is not None:
            scratch_last[scratch_slot] = last_pi

    no_residency = policy == "two-page"

    def observe(request, hit, relative, evicted):
        if no_residency:
            append(request, False, None, None)
        else:
            append(request, hit, relative, evicted)

    report = replay(schedule, policy="none" if no_residency else policy, on_request=observe)
    for phase, stats in totals.items():
        expected = report["decisions"][phase]
        if no_residency:
            expected = dict(sd_sector_bytes=expected["uncached_sector_bytes"],
                            pi_valid_bytes=expected["pi_valid_bytes"], hit_sector_bytes=0)
        if tuple(stats.values()) != tuple(expected[k] for k in
                ("sd_sector_bytes", "pi_valid_bytes", "hit_sector_bytes")):
            raise ValueError(f"placement changed replay traffic: {phase}")
    return dict(policy=policy, scratch=scratch, pins=list(pins.values()), requests=requests,
                traffic=dict(totals), layout={k: 0 if no_residency else report[k] for k in
                ("dense_backing_bytes", "expert_slot_bytes", "expert_slots")},
                final_slots=[dict(layer=slot["layer"], expert=slot["expert"],
                                  page_offsets=[cart_offset(rel) for rel in range(
                                      slot["address"], slot["address"] + report["expert_slot_bytes"], PAGE)])
                             for slot in report["final_slots"]])


def two_page(schedule):
    totals = defaultdict(lambda: dict(sd_bytes=0, pi_bytes=0, hit_bytes=0))
    for request in schedule["requests"]:
        parts = file_slices(request)
        phase = totals[request["phase"]]
        phase["sd_bytes"] += sum(p["sectors"] * SECTOR for p in parts)
        phase["pi_bytes"] += sum(p["pi_bytes"] for p in parts)
    return dict(totals)


def media_prices(traffic):
    """Service-only sensitivities, with the TBLP PI bracket held fixed."""
    return {label: {
        phase: dict(sd_s=sd, pi_s=pi, serial_s=sd + pi, independent_floor_s=max(sd, pi))
        for phase, values in traffic.items()
        for sd, pi in [(values["sd_bytes"] / sd_rate, values["pi_bytes"] * 27498 / 28416 / 46875000)]
    } for label, sd_rate in (("isolated_SD_sensitivity", 19935000),
                             ("historical_list_sensitivity", 10381000))}


def independent_schedule(requests, sd_rate, *, row_cost_s=0, disjoint_slowdown=0, details=False):
    """Price posted SD with PI-idle issue/poll and immediate consumer release."""
    events = {}
    ends = {}
    pi_starts = []
    pi_ends = []
    sd_end = sd_start = 0
    sd_ranges = []
    contention = defaultdict(lambda: dict(disjoint_pi_ops=0, sd_pi_overlap_s=0.0, extra_pi_service_s=0.0))
    per_transfer_last = {}

    def pi_idle(time):
        index = bisect_right(pi_starts, time) - 1
        if index >= 0 and pi_starts[index] < time < pi_ends[index]:
            return pi_ends[index]
        return time

    def cost(row, rail):
        switches = 0
        for span in row["spans"]:
            tags = span[rail + "_sdram"]
            if tags is None:
                continue
            first, last = tags["first_bank_row"], tags["last_bank_row"]
            switches += last - first + int(rail in per_transfer_last and first != per_transfer_last[rail])
            per_transfer_last[rail] = last
        return switches * row_cost_s

    for row in requests:
        op = row["op_id"]
        if row["sd_bytes"]:
            start = pi_idle(max(events.get(dep, 0) for dep in row["sd_issue_after"]))
            sd_start = start
            sd_end = start + row["sd_bytes"] / sd_rate + cost(row, "sd")
            sd_ranges = [(p["cart_offset"], p["cart_offset"] + p["sectors"] * SECTOR)
                         for p in row["spans"]]
            events[op + ".sd_ready"] = pi_idle(sd_end)
        start = max(events.get(dep, 0) for dep in row["pi_issue_after"])
        service = row["pi_bytes"] * 27498 / 28416 / 46875000 + cost(row, "pi")
        overlap_start = max(start, sd_start)
        if details and overlap_start < min(sd_end, start + service):
            pi_ranges = [(p["cart_offset"] + p["pi_offset"],
                          p["cart_offset"] + p["pi_offset"] + p["pi_bytes"]) for p in row["spans"]]
            if all(a >= d or b <= c for a, b in pi_ranges for c, d in sd_ranges):
                # Only the work inside the overlapping interval runs slower.
                remaining = service - (overlap_start - start)
                overlap_work = min(remaining, (sd_end - overlap_start) / (1 + disjoint_slowdown))
                extra = overlap_work * disjoint_slowdown
                stats = contention[row["phase"]]
                stats["disjoint_pi_ops"] += 1
                stats["sd_pi_overlap_s"] += overlap_work + extra
                stats["extra_pi_service_s"] += extra
                service += extra
        done = start + service
        pi_starts.append(start)
        pi_ends.append(done)
        events[op + ".pi_join"] = done
        events[op + ".release"] = max(events[dep] for dep in row["use_after"])
        ends[row["phase"]] = events[op + ".release"]
    previous = 0
    durations = {}
    for phase, end in ends.items():
        durations[phase] = end - previous
        previous = end
    if details:
        return dict(wall_s=durations, contention=dict(contention))
    return durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--policy", choices=("count", "recent", "two-page"), default="count")
    parser.add_argument("--ranges", type=Path, help="JSON with cart_offsets and exclusions, byte intervals")
    parser.add_argument("--linked", type=Path, nargs=2, metavar=("BASE", "CPSAT_ORDER"))
    args = parser.parse_args()
    schedule = json.loads(args.schedule.read_text())
    ranges = json.loads(args.ranges.read_text()) if args.ranges else {
        "cart_offsets": [APERTURE], "exclusions": []}
    allowed, excluded = ranges["cart_offsets"], ranges["exclusions"]
    result = build(schedule, policy=args.policy, allowed=allowed, excluded=excluded)
    baseline = two_page(schedule)
    result.update(schema="tick-v8-ds4-placement-v1", device_admitted=False,
                  image_bytes=schedule["image_bytes"], case=schedule["case"], ranges=ranges,
                  ram=[dict(slot=i, address=None, relative_offset=i * RAM_STRIDE + RAM_GUARD,
                            capacity=RAM_STRIDE - 2 * RAM_GUARD) for i in range(2)],
                  transport=dict(backend="mode6-pwd0", serialized_default=True,
                                 independent_requires="verified disjoint SD and PI service"),
                  image_c_sdram=dict(bank_row_bits=[25, 11], allocation_page_bytes=PAGE,
                                     stream_transitions=row_transitions(result["requests"]),
                                     modeled_list_sd_visits_16b={
                                         phase: count["sd_bytes"] // 16
                                         for phase, count in result["traffic"].items()
                                     },
                                     hardware_visit_and_pi_reopen_counts="unobserved",
                                     row_transition_cost_status="unmeasured sensitivity",
                                     disjoint_pi_slowdown_sensitivity=TBLQ_PI_SLOWDOWN),
                  two_page_traffic=baseline,
                  rates=dict(candidate=media_prices(result["traffic"]), two_page=media_prices(baseline)),
                  independent_zero_consumer_s={
                      "isolated_SD_sensitivity": independent_schedule(result["requests"], 19935000),
                      "historical_list_sensitivity": independent_schedule(result["requests"], 10381000),
                      "tblq_disjoint_PI_sensitivity": independent_schedule(
                          result["requests"], 19935000, disjoint_slowdown=TBLQ_PI_SLOWDOWN, details=True),
                      "one_us_per_stream_row_transition_sensitivity": independent_schedule(
                          result["requests"], 19935000, row_cost_s=1e-6),
                  })
    if args.linked:
        base, order = (json.loads(path.read_text()) for path in args.linked)
        result["linked_gate_control"] = export_staged_plan(
            base, cart_slots=2, ram_slots=2, issue_order=order["issue_order"])
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
