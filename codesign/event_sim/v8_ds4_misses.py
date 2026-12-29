"""Rank DS4 misses and replay exact decode fills into unused cart spans."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .v8_ds4_placement import APERTURE, CART_BASE, PAGE, SECTOR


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
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.plan.read_text())), indent=2))


if __name__ == "__main__":
    main()
