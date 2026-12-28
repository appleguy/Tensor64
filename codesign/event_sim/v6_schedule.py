"""Order-preserving c128 v6 scheduling on recorded Image C component timings.

One SD scratch extent, single-issue PI, two alternating band buffers. The
router exposes exactly one group. Persistent expert prefixes live outside
scratch and are selected using other prompts only. All times are Count.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys

from ..planner import route_cache
from .image_c_sd import EXPERT_BANDS, EXPERT_BYTES, PI_PAGE_BYTES, RING_SLOTS, _price_pi
from .image_c_sd_gate import IDLE_COUNT
from .image_c_sd_resident_history import checked_cases
from .pi_cuts import pi_cuts
from .tinybrain_v6 import LAYERS, TICK_HZ, TOP, dense_cart_placement, dense_embedding_pi
from .v6_trace import read_trace

SECTOR = 512
PAGE = PI_PAGE_BYTES // SECTOR
BUNDLE = EXPERT_BYTES // SECTOR
K144 = (144,) + (PAGE,) * 9
BANDS = len(EXPERT_BANDS)
MS = 1000 / TICK_HZ
SIZES = (BUNDLE, PAGE, 2 * PAGE)


@dataclass(frozen=True)
class Service:
    name: str
    dat: tuple
    gaps: tuple
    consumer: tuple
    gates: tuple
    post: tuple
    pi: dict
    launch: int
    join: int
    visibility: int = 200
    poll: int = 350


def profiles(watch, resident):
    """Separate recorded raw clocks from original unrecorded guest costs."""
    cases = checked_cases(watch, ("tile", "resident", "resident", "tile") * 2)
    guests = checked_cases(resident, ("tile", "resident", "resident", "tile"))
    if not watch["trace_usable"]:
        raise ValueError("missing K144 controller trace")
    donors = [c for c in guests if c["arm"] == "resident"]
    synchronous = {}
    launches, joins = [], []
    for guest in donors:
        if ([p["jobs"] for p in guest["publications"]] != [10, 6, 4, 6, 4, 6, 4]
                or tuple(guest["sectors_per_descriptor"]) != K144
                or len(guest["consumer_spans"]) != TOP * BANDS):
            raise ValueError("expected original K144 resident fixture")
        for transfer in guest["transfers"]:
            if "nested_band" in transfer:
                launches.append(transfer["launch_hi"] - transfer["launch_lo"])
                joins.append(transfer["end"] - transfer["join_lo"])
            else:
                synchronous.setdefault(transfer["bytes"], []).append(
                    transfer["end"] - transfer["start"])
    prices = {size: round(median(times)) for size, times in synchronous.items()}
    result = []
    for case, guest in zip((cases[1], cases[6]), donors, strict=True):
        jobs = case["trace"]["jobs"]
        if (tuple(j["sectors"] for j in jobs) != K144 * TOP
                or case["trace"]["lost"] or case["trace"]["problems"]):
            raise ValueError("need all forty marked jobs")
        result.append(Service(
            case["case"], tuple(round(j["dat_ns"] * TICK_HZ / 1e9) for j in jobs),
            tuple(round((j["gap_ns"] or 0) * TICK_HZ / 1e9) for j in jobs),
            tuple(c["count"] for c in guest["consumer_spans"]),
            tuple(g["count"] for g in guest["gate_spans"]),
            tuple(p["count"] for p in guest["publications"]),
            prices, round(median(launches)), round(median(joins))))
    return result


def fragments(prefix, hot, scratch):
    """Return ordered (cart byte offset, size, local descriptor fence) by band.

    A short resident prefix may specify one physical cart base per page.
    Each page stays intact, even when it spans two logical bands.
    """
    pages = hot if isinstance(hot, (tuple, list)) else None
    if pages is not None:
        if (prefix not in (PAGE, 2*PAGE) or len(pages)*PAGE != prefix
                or len(set(pages)) != len(pages)
                or any(a < 0 or a % PI_PAGE_BYTES for a in pages)):
            raise ValueError("invalid physical prefix pages")
        hot = 0  # cut by logical page, then map to the corresponding base
    if (prefix not in (0, *SIZES) or scratch % PI_PAGE_BYTES
            or (prefix in (PAGE, 2 * PAGE) and hot % PI_PAGE_BYTES)):
        raise ValueError("invalid resident prefix or scratch alignment")
    cold_ends = tuple(accumulate(K144[:10 - prefix // PAGE], initial=prefix))
    offset = 0
    parts = []
    for size in EXPERT_BANDS:
        end = offset + size
        band = []
        for pinned, base, limit in ((True, hot, min(end, prefix * SECTOR)),
                                    (False, scratch, end)):
            if offset >= limit:
                continue
            for address, length in pi_cuts(base + offset, limit - offset, PI_PAGE_BYTES):
                if pinned and pages is not None:
                    page, within = divmod(offset, PI_PAGE_BYTES)
                    address = pages[page]+within
                offset += length
                fence = 0 if pinned else bisect_left(cold_ends, ceil(offset / SECTOR))
                band.append((address, length, fence))
        parts.append(band)
    return parts


def replay(service, sources, scratch, *, partial=False, detail=False, redispatch=False):
    """Run one routed group. Acknowledgements apply only after a PI join.

    Enable redispatch to revisit publication on each idle or unfinished
    synchronous transfer, as in the guest. False preserves earlier studies.
    """
    if len(sources) != TOP:
        raise ValueError("expected four ordered (prefix sectors, cart offset) pairs")
    parts = [band for prefix, hot in sources for band in fragments(prefix, hot, scratch)]
    jobs = [0 if p == BUNDLE else 10 - p // PAGE for p, _ in sources]
    cold = [i for i, n in enumerate(jobs) if n]
    first = tuple(accumulate(jobs, initial=0))
    if first[-1] > RING_SLOTS:
        raise ValueError("descriptor ring overflow")
    now = head = 0
    ack = [0] * TOP
    raw, observed, launches, events = [], [], [], []
    tally = Counter()

    def event(kind, start, end, **args):
        if detail:
            events.append(dict(kind=kind, start=start, end=end, **args))

    def publish(rank, offset, count, band, price, previous=None):
        nonlocal now
        if len(raw) != first[rank] + offset:
            raise ValueError("SD publication out of order")
        start = now
        now += price
        tally["post"] += price
        event("post", start, now, rank=rank, band=band, jobs=count, first=len(raw),
              head=head, previous_ack=ack[previous] if previous is not None else 0)
        sector = sources[rank][0] + sum(K144[:offset])
        if previous is not None and sector + sum(K144[offset:offset + count]) > ack[previous]:
            raise ValueError("publication would overwrite unread scratch")
        for job in range(offset, offset + count):
            index = rank * 10 + job
            gap = service.gaps[index] if raw else 0
            begin = max(now, raw[-1] + gap) if raw else now
            finish = begin + service.dat[index]
            tally["dat"] += service.dat[index]
            tally["gaps"] += gap
            raw.append(finish)
            event("sd", begin, finish, rank=rank, job=len(raw) - 1,
                  sector=sector, sectors=K144[job], cart=scratch + sector * SECTOR,
                  visible=finish + service.visibility)
            sector += K144[job]

    def dispatch(band):
        # A 256-sector hot page replaces one job. Keep the original physical
        # HEAD >= 8 and ACK guards. Never write the successor past sector 1424.
        for pos, (prev, rank) in enumerate(zip(cold, cold[1:])):
            prefix_jobs = 6 - sources[rank][0] // PAGE
            if len(raw) == first[rank] and head >= first[prev] + 8 and ack[prev] >= 1424:
                publish(rank, 0, prefix_jobs, band, service.post[1 + 2 * pos], prev)
            if len(raw) == first[rank] + prefix_jobs and ack[prev] == BUNDLE:
                publish(rank, prefix_jobs, 4, band, service.post[2 + 2 * pos], prev)

    def poll(band):
        nonlocal now, head
        if head == len(raw):
            return
        sample = now + service.poll // 2
        previous = head
        head = bisect_right(raw, sample - service.visibility, lo=head)
        event("head", now, now + service.poll, band=band, before=previous, after=head)
        now += service.poll
        tally["poll"] += service.poll
        tally["empty_polls"] += head == previous
        observed.extend([now] * (head - previous))

    def fence(band, part):
        rank = band // BANDS
        local = parts[band][part][2]
        return first[rank] + local if local else 0

    def duration(size):
        return service.pi[size] if size in service.pi else _price_pi(size)

    if cold:
        publish(cold[0], 0, jobs[cold[0]], 0, service.post[0])
    carried = False
    for band, pieces in enumerate(parts):
        rank, local = divmod(band, BANDS)
        dispatch(band)
        for part in range(int(carried), len(pieces)):
            address, size, _ = pieces[part]
            required = fence(band, part if partial else -1)
            while head < required:
                if len(raw) == head:
                    raise ValueError("consumer waits for an unpublished descriptor")
                now += IDLE_COUNT
                tally["idle"] += IDLE_COUNT
                poll(band)
                if redispatch:
                    dispatch(band)
            end = now + duration(size)
            if not part and band == 0:
                tally["first_pi"] = now
            event("pi", now, end, cart=address, size=size, band=band,
                  slot=band % 2, head=head, required=required, carried=False)
            tally["pi_exposed"] += end - now
            now = end
            ack[rank] += size // SECTOR
            poll(band)
            if redispatch and part+1 < len(pieces):
                dispatch(band)

        carried = local + 1 < BANDS and head >= fence(band + 1, 0 if partial else -1)
        if carried:
            address, size, _ = parts[band + 1][0]
            launches.append(band + 1)
            now += service.launch
            finish = now + duration(size)
            event("pi", now, finish, cart=address, size=size, band=band + 1,
                  slot=(band + 1) % 2, head=head,
                  required=fence(band + 1, 0 if partial else -1), carried=True)
        event("consume", now, now + service.consumer[band], band=band, slot=band % 2)
        now += service.consumer[band]
        tally["consume"] += service.consumer[band]
        if carried:
            tally["overlap"] += min(service.consumer[band], duration(size))
            tally["pi_exposed"] += max(0, finish - now) + service.launch + service.join
            now = max(now, finish) + service.join
            ack[rank] += size // SECTOR
        poll(band)
        if local == 15:
            event("gate", now, now + service.gates[rank], rank=rank)
            now += service.gates[rank]
            tally["gate"] += service.gates[rank]
    if ack != [BUNDLE] * TOP or head != first[-1]:
        raise ValueError("incomplete layer")
    if now != sum(tally[k] for k in ("post", "poll", "pi_exposed", "consume", "idle", "gate")):
        raise ValueError("host wall conservation failure")
    tally.update(wall=now, descriptors=len(raw), carries=len(launches),
                 raw_end=raw[-1] if raw else 0, last_head=observed[-1] if raw else 0,
                 visibility_lag=sum(h - r for h, r in zip(observed, raw, strict=True)))
    return dict(count=dict(tally), launches=launches, events=events)


def memory(bounded):
    layout = dense_cart_placement(bounded_usb=bounded)
    pages = []
    for begin, end in ((layout["cold_scratch"][1], layout["usb"][0]),
                       (layout["usb"][1], layout["save"][0])):
        pages.extend(range(ceil(begin / PI_PAGE_BYTES) * PI_PAGE_BYTES,
                           end - PI_PAGE_BYTES + 1, PI_PAGE_BYTES))
    return layout, pages


def prefix_memory(attention_extents, extension):
    """Bind extra page-zero destinations only within released attention space.

    The original 69 pins and eight transient slots retain their order. The
    whole-expert slots describe an alternative use of that same memory.
    """
    layout, pages = memory(False)
    start, end = layout["attention"]
    live = sorted((int(lo), int(hi)) for lo, hi in attention_extents)
    previous = start
    for lo, hi in live:
        if not previous <= lo < hi <= end:
            raise ValueError("overlapping or out-of-bounds attention")
        previous = hi
    if not live:
        raise ValueError("missing live attention")
    extra = list(extension)
    if len(set(extra)) != len(extra):
        raise ValueError("duplicate pin")
    for address in extra:
        stop = address + PI_PAGE_BYTES
        if (address % PI_PAGE_BYTES or address < start or stop > end or
                any(address < hi and lo < stop for lo, hi in live)):
            raise ValueError("pin conflicts with live data or needs outside padding")
    fixed = {k: layout[k] for k in ("boot", "head", "cold_scratch", "usb", "save")}
    return dict(fixed=fixed, attention=live, pins=pages[:-8] + extra, early=pages[-8:])


def allocate(train, layout, pages, size):
    """Rank keys on other prompts. A two-page pin cannot straddle USB."""
    if size == BUNDLE:
        offsets = layout["hot_offsets"]
    else:
        offsets = []
        for address in pages:
            if offsets and address < offsets[-1] + size * SECTOR:
                continue
            if address + (size - PAGE) * SECTOR in pages:
                offsets.append(address)
    frequencies = route_cache.frequencies(train, LAYERS)
    ranked = sorted((-n, layer, expert) for layer, counts in enumerate(frequencies)
                    for expert, n in counts.items())
    return {(layer, expert): (size, address)
            for (_, layer, expert), address in zip(ranked, offsets)}


def summarize(values):
    ordered = sorted(values)
    return dict(mean=mean(values), p50=median(ordered),
                p95=ordered[ceil(.95 * len(values)) - 1], worst=max(values))


def projection(original, archive, histogram):
    """Recover .313 per-step times from archived component prices."""
    reference = original["histories"]["static"]
    if histogram != reference["layer_counts"]:
        raise ValueError("static history differs from the archived control")
    scene = reference["scenarios"]["resident"]["128"]
    count = scene["count"]
    fixed = sum(count[k] for k in ("head", "combine", "fixed_body"))
    fixed += count.get("final_norm", count.get("router"))
    cold = archive["cold_chain_count"]["resident"]
    hot = archive["generic_hot_prefix_count"]
    prices = [cold["wall"][i] + hot[TOP - i] + (cold["setup"] if i == TOP else 0)
              for i in range(TOP + 1)]
    return fixed, prices, scene["mean_ms"]


def simulate(control, archive, services, bounded):
    label = "bounded_usb" if bounded else "full_usb"
    layout, pages = memory(bounded)
    original = archive["layouts"][label]
    if layout != original["placement"]:
        raise ValueError("cart geometry changed")
    scratch = layout["cold_scratch"][0]
    sequences = {name: [step.layers for step in seq[1:]] for name, seq in control.items()}
    rows, folds, histogram = [], [], [0] * (TOP + 1)
    for fold, (name, sequence) in enumerate(control.items()):
        train = [seq for key, seq in sequences.items() if key != name]
        maps = {s: allocate(train, layout, pages, s) for s in SIZES}
        folds.append({str(s): [[layer, expert, address] for (layer, expert), (_, address)
                              in pins.items()] for s, pins in maps.items()})
        for index, step in enumerate(sequence[1:], 1):
            groups = {}
            for size, pins in maps.items():
                groups[size] = [tuple(pins.get((layer, expert), (0, 0)) for expert in choices)
                                for layer, choices in enumerate(step.layers)]
            misses = [sum(p == 0 for p, _ in group) for group in groups[BUNDLE]]
            for n in misses:
                histogram[n] += 1
            rows.append((fold, index, step, groups, misses))
    fixed, prices, expected = projection(original, archive, histogram)
    base = [fixed + dense_embedding_pi(step.input_id, layout["head"][0])
            + sum(prices[n] for n in misses) for _, _, step, _, misses in rows]
    if len(rows) != archive["tokens"] or abs(mean(base) * MS - expected) > 1e-6:
        raise ValueError("archived .313 token cost mismatch")

    @lru_cache(None)
    def layer_cost(repeat, signature, partial):
        return replay(services[repeat], signature, scratch, partial=partial)["count"]

    scenarios = {}
    for size in SIZES:
        # A PI fragment can carry once its own bytes are observed. Its next
        # fragment still needs a separate fence before the band can execute.
        for partial in (False, True):
            key = f"{size}_{'fragment' if partial else 'band'}"
            paired = []
            for repeat, service in enumerate(services):
                counts = Counter()
                step_costs = []
                for _, _, _, groups, _ in rows:
                    total = 0
                    for group in groups[size]:
                        # Only page residue affects PI service. Retain absolute
                        # addresses in the exported map and detailed replay.
                        signature = tuple((p, a % PI_PAGE_BYTES) for p, a in group)
                        layer = layer_cost(repeat, signature, partial)
                        counts.update(layer)
                        total += layer["wall"]
                    step_costs.append(total)
                if size == BUNDLE and not partial:
                    delta = [0] * len(base)
                else:
                    reference = scenarios[f"{BUNDLE}_band"][repeat]["expert_count"]
                    delta = [a - b for a, b in zip(step_costs, reference, strict=True)]
                elapsed = [(a + b) * MS for a, b in zip(base, delta, strict=True)]
                by_prompt = [mean(d * MS for d, row in zip(delta, rows, strict=True)
                                  if row[0] == fold) for fold in range(len(folds))]
                paired.append(dict(profile=service.name, anchored_ms=summarize(elapsed),
                                   delta_ms=summarize([d * MS for d in delta]),
                                   faster=sum(d < 0 for d in delta), slower=sum(d > 0 for d in delta),
                                   tied=delta.count(0), prompt_delta_ms=by_prompt,
                                   expert_count=step_costs, mean_per_token={
                                       k: value / len(base) for k, value in counts.items()}))
            scenarios[key] = paired

    # Export a real route and all its layer events, selected for proximity to
    # the old median. Never select a different policy using the current token.
    example = sorted(range(len(base)), key=base.__getitem__)[len(base) // 2]
    fold, index, step, groups, _ = rows[example]
    witnesses = {}
    for size in SIZES:
        witnesses[str(size)] = [dict(
            ids=step.layers[i], sources=group,
            **replay(services[0], group, scratch, detail=True))
            for i, group in enumerate(groups[size])]
    return dict(layout=layout, prefix_pages=len(pages), pin_maps=folds,
                static_histogram=histogram, steps=[[f, i] for f, i, *_ in rows],
                original_count=base, original_ms=summarize([v * MS for v in base]),
                scenarios=scenarios, example=dict(fold=fold, step=index, profile=services[0].name,
                                                 fence="band", layers=witnesses))


def treatment(services, resident, scratch):
    """Keep all four real ranks and change only the first expert's source."""
    result = []
    for service, case in zip(services, (resident["cases"][1], resident["cases"][2]), strict=True):
        arms = {}
        for prefix in (0, PAGE, 2 * PAGE):
            sources = [(prefix, scratch + 10 * PI_PAGE_BYTES)] + [(0, 0)] * 3
            arms[prefix] = replay(service, sources, scratch, detail=True)
        ref = arms[0]
        result.append(dict(profile=service.name, control=case["case"], arms=arms,
                           wall_error=ref["count"]["wall"] - case["total_count"],
                           lost=sorted(set(case["launch_ids"]) - set(ref["launches"])),
                           extra=sorted(set(ref["launches"]) - set(case["launch_ids"]))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="native v6 STEP file or - for stdin")
    parser.add_argument("evidence", type=Path, help="Image C receipt directory")
    parser.add_argument("--events", type=Path, help="write example timelines separately")
    args = parser.parse_args()
    with sys.stdin if args.trace == "-" else open(args.trace) as stream:
        arms, _ = read_trace(stream)
    root = args.evidence
    archive = json.loads((root / "resident-history-integration/replay.json").read_text())
    resident = json.loads((root / "chain-resident-measured/comparison.json").read_text())
    watch = json.loads((root / "chain-resident-watch-measured/comparison.json").read_text())
    services = profiles(watch, resident)
    result = {"evidence": "SIM-CONDITIONAL", "context": 128, "ticks_per_second": TICK_HZ,
              "control": "e02bf71b89024069bb93edb17984151a"}
    events = {}
    for name, bounded in (("full_usb", False), ("bounded_usb", True)):
        row = simulate(arms[8, "free"], archive, services, bounded)
        events[name] = row.pop("example")
        result[name] = row
    result["treatment"] = treatment(services, resident, result["full_usb"]["layout"]["cold_scratch"][0])
    if args.events:
        args.events.write_text(json.dumps(events) + "\n")
    else:
        result["events"] = events
    print(json.dumps(result))


if __name__ == "__main__":
    main()
