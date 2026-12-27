"""Opt-in forecast for a contiguous compact Q8 head with two staging slots."""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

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


def page_fragments(band, *, aligned):
    """Split in cart order, retaining the actual bytes of both requests."""
    offset = 0 if aligned else (band * BAND_BYTES) % PAGE_BYTES
    prefix = min(BAND_BYTES, PAGE_BYTES - offset)
    return (prefix, BAND_BYTES - prefix) if prefix < BAND_BYTES else (prefix,)


def layout(bands):
    """Compare aligned one-page slots with a dense page-aligned start."""
    requests = sum(len(page_fragments(band, aligned=False)) for band in range(bands))
    return dict(payload_bytes=bands * BAND_BYTES, padded_allocation_bytes=bands * PAGE_BYTES,
                padding_bytes=bands * (PAGE_BYTES - BAND_BYTES),
                tight_end_padding_bytes=(bands - 1) * (PAGE_BYTES - BAND_BYTES),
                padded_requests=bands, dense_requests=requests)


def boot_receipt_projection(result, *, extra_request_count=2000):
    """Use verified boot brackets to project a one-outstanding-request pipeline."""
    if not isfinite(extra_request_count) or extra_request_count < 0:
        raise ValueError("expected a nonnegative extra request cost")
    board = result["board"]
    cases = result["cases"]
    if (result["mode"] != "boot" or board["bytes"] != BAND_BYTES
            or tuple(board[k] for k in ("lat", "pwd", "pgs", "rls")) != (64, 18, 7, 3)
            or [c["mode"] for c in cases] != ["serial", "overlap", "overlap", "serial"]
            or any(not c["ok"] or len(c["bands"]) != 8 for c in cases)):
        raise ValueError("expected the verified eight-band boot ABBA receipt")
    serial = (cases[0], cases[3])
    overlap = cases[1:3]
    isolated = mean(b["join_hi"] - b["launch_hi"] for c in serial for b in c["bands"])
    serial_compute = mean(b["compute"] for c in serial for b in c["bands"])
    serial_control = result["serial"]["wall"] / 8 - isolated - serial_compute
    # Each next fill runs during the previous band's compute. The final band
    # is the uncontended drain, and the first fill is already fully exposed.
    later = [(b, previous) for c in overlap for previous, b in zip(c["bands"], c["bands"][1:])]
    launch = mean(b["launch"] for b, _ in later)
    lead = mean(previous["compute_lo"] - b["launch_hi"] for b, previous in later)
    concurrent_compute = mean(previous["compute"] for _, previous in later)
    matched_compute = mean(b["compute"] for c in serial for b in c["bands"][:-1])
    concurrent_pi = mean(b["join_hi"] - b["launch_hi"] for b, _ in later)
    matched_pi = mean(b["join_hi"] - b["launch_hi"] for c in serial for b in c["bands"][1:])
    handoff = mean(nxt["launch_lo"] - b["join_hi"] for c in overlap
                   for b, nxt in zip(c["bands"][1:], c["bands"][2:]))
    first_fill = mean(c["bands"][1]["launch_lo"] for c in overlap)
    drain = mean(c["total"] - c["bands"][-1]["join_hi"] for c in overlap)
    prep = result["vector_prep"]["total"]

    def project(bands, aligned, *, larger_first=False):
        serial_wall = bands * (serial_control + isolated + serial_compute)
        overlap_wall = first_fill + drain
        saved_compute = 0
        for index in range(1, bands):
            parts = page_fragments(index, aligned=aligned)
            if larger_first:
                parts = sorted(parts, reverse=True)
            first_pi = concurrent_pi * parts[0] / BAND_BYTES
            # A short prefix only contends over the fraction of compute it covers.
            exposure = min(1, first_pi / matched_compute)
            compute = matched_compute + (concurrent_compute - matched_compute) * exposure
            saved_compute += min(first_pi, lead + compute)
            overlap_wall += launch + max(first_pi, lead + compute)
            if len(parts) == 2:
                serial_wall += extra_request_count
                overlap_wall += extra_request_count + isolated * parts[1] / BAND_BYTES
        overlap_wall += (bands - 2) * handoff
        return dict(serial=serial_wall, overlap=overlap_wall,
                    saved_count=serial_wall - overlap_wall, overlapped_service_count=saved_compute,
                    serial_with_prep=serial_wall + prep, overlap_with_prep=overlap_wall + prep)

    return dict(
        count_hz=TICK_HZ, prep_count=prep, extra_request_count=extra_request_count,
        isolated_pi_count=isolated, concurrent_pi_count=concurrent_pi,
        matched_pi_count=matched_pi, serial_control_count=serial_control,
        serial_compute_count=serial_compute, matched_compute_count=matched_compute,
        concurrent_compute_count=concurrent_compute, concurrent_launch_count=launch,
        compute_lead_count=lead, handoff_count=handoff,
        first_fill_count=first_fill, drain_count=drain,
        aligned_8=project(8, True), aligned_250=project(BANDS, True),
        dense_250=project(BANDS, False),
        dense_larger_first_250=project(BANDS, False, larger_first=True),
        dense_layout=layout(BANDS),
    )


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
    parser.add_argument("--boot-receipt", action="store_true",
                        help="use the verified boot ABBA pipeline comparison instead")
    parser.add_argument("--extra-request-count", type=float,
                        help="extra launch/ack Count for each dense suffix in the boot projection")
    for option in ("pi-count", "launch", "join", "concurrent-pi-extra", "concurrent-compute-extra"):
        parser.add_argument("--" + option, type=float)
    args = vars(parser.parse_args())
    result = json.loads(args.pop("capture").read_text())
    boot_receipt = args.pop("boot_receipt")
    extra = args.pop("extra_request_count")
    result = result.get("result", result)
    prices = {key: value for key, value in args.items() if value is not None}
    if boot_receipt:
        if prices:
            parser.error("generic forecast costs cannot be combined with --boot-receipt")
        projection = boot_receipt_projection(result, **({"extra_request_count": extra} if extra is not None else {}))
    else:
        if extra is not None:
            parser.error("--extra-request-count requires --boot-receipt")
        projection = forecast(result, **prices)
    print(json.dumps(projection, indent=2))


if __name__ == "__main__":
    main()
