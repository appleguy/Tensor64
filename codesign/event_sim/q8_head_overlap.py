"""Opt-in forecast for a contiguous compact Q8 head with two staging slots."""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path

from .projection_tick import PI_MB_S, PI_SETUP_US, TICK_HZ
from .q8_head_padded import BANDS, resident_costs
from .q8_pi_phase import PAIR_BYTES

BAND_BYTES = sum(PAIR_BYTES)
PAGE_BYTES = 128 * 1024


def schedule(bands, pi_count, compute_count, *, overlap, launch=0, join=0,
             concurrent_pi_extra=0, concurrent_compute_extra=0):
    """Time from first launch, with one fill per band and no final prefetch."""
    if type(bands) is not int or bands < 1 or any(
        not isfinite(cost) or cost < 0 for cost in
        (pi_count, compute_count, launch, join, concurrent_pi_extra, concurrent_compute_extra)
    ):
        raise ValueError("expected a positive band count and nonnegative service costs")

    def issue(start, band, pi_extra=0):
        return dict(band=band, slot=band % 2, launch=start,
                    pi_ready=start + launch + pi_count + pi_extra)

    rows = [issue(0, 0)]
    now = rows[0]["pi_ready"] + join
    rows[0].update(exposed_wait=pi_count, acknowledged=now)
    for band in range(bands):
        prefetched = overlap and band + 1 < bands
        pending = issue(now, band + 1, concurrent_pi_extra) if prefetched else None
        compute_start = now + launch if prefetched else now
        now = compute_start + compute_count + (concurrent_compute_extra if prefetched else 0)
        rows[band].update(compute_start=compute_start, compute_end=now)
        if band + 1 == bands:
            break
        if pending is None:
            pending = issue(now, band + 1)
            wait = pi_count
        else:
            wait = max(0, pending["pi_ready"] - now)
        now = max(now, pending["pi_ready"]) + join
        pending.update(exposed_wait=wait, acknowledged=now)
        rows.append(pending)
    return dict(wall=now, fills=rows, exposed_pi_wait=sum(row["exposed_wait"] for row in rows),
                final_compute_count=rows[-1]["compute_end"] - rows[-1]["compute_start"])


def layout(bands):
    """Compare aligned one-page slots with a dense page-aligned start."""
    splits = sum((band * BAND_BYTES) % PAGE_BYTES + BAND_BYTES > PAGE_BYTES
                 for band in range(bands))
    return dict(payload_bytes=bands * BAND_BYTES, padded_allocation_bytes=bands * PAGE_BYTES,
                padding_bytes=bands * (PAGE_BYTES - BAND_BYTES),
                tight_end_padding_bytes=(bands - 1) * (PAGE_BYTES - BAND_BYTES),
                padded_requests=bands, dense_requests=bands + splits)


def forecast(result, *, pi_count=None, launch=0, join=0,
             concurrent_pi_extra=0, concurrent_compute_extra=0):
    measured = resident_costs(result, break_control=True)
    resident = measured["arms"]["live_pos_fp16_intr0"]["mean_count"]["band_total"]
    prep = measured["vector_prep"]["total"]
    if pi_count is None:
        pi_count = ceil((BAND_BYTES / PI_MB_S + PI_SETUP_US) * TICK_HZ / 1e6)
    comparisons = {}
    for bands in (8, BANDS):
        serial = schedule(bands, pi_count, resident, overlap=False, launch=launch, join=join)
        overlap = schedule(bands, pi_count, resident, overlap=True, launch=launch, join=join,
                           concurrent_pi_extra=concurrent_pi_extra,
                           concurrent_compute_extra=concurrent_compute_extra)
        if bands == BANDS:
            serial.pop("fills")
            overlap.pop("fills")
        comparisons[bands] = dict(serial=serial, overlap=overlap, layout=layout(bands),
                                  saved_count=serial["wall"] - overlap["wall"],
                                  serial_with_prep=serial["wall"] + prep,
                                  overlap_with_prep=overlap["wall"] + prep)
    return dict(count_hz=TICK_HZ, prep_count=prep, pi_count=pi_count, resident_count=resident,
                band_bytes=BAND_BYTES, launch_count=launch, join_count=join,
                concurrent_pi_extra=concurrent_pi_extra,
                concurrent_compute_extra=concurrent_compute_extra, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="verified padded BREAK comparison")
    for option in ("pi-count", "launch", "join", "concurrent-pi-extra", "concurrent-compute-extra"):
        parser.add_argument("--" + option, type=float)
    args = vars(parser.parse_args())
    result = json.loads(args.pop("capture").read_text())
    print(json.dumps(forecast(result.get("result", result),
                              **{key: value for key, value in args.items() if value is not None}),
                     indent=2))


if __name__ == "__main__":
    main()
