"""Opt-in forecast for a contiguous compact Q8 head with two staging slots."""

import argparse
import json
from math import ceil, gcd, isfinite
from pathlib import Path
from statistics import mean

from .projection_tick import PI_MB_S, PI_SETUP_US, TICK_HZ
from .q8_head_padded import BANDS, CALLS, resident_costs
from .q8_pi_phase import PAIR_BYTES

BAND_BYTES = sum(PAIR_BYTES)
PAGE_BYTES = 128 * 1024
CHECKPOINT_MARGIN_COUNT = 2500


def tuned_pi_count(size):
    return ceil((size / PI_MB_S + PI_SETUP_US) * TICK_HZ / 1e6)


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


def tuned_dense_forecast(result, *, extra_request_count=0):
    """Forecast the eight dense ABAB fills with the frozen tuned byte price."""
    if not isfinite(extra_request_count) or extra_request_count < 0:
        raise ValueError("expected nonnegative extra request control Count")
    measured = resident_costs(result, break_control=True)
    compute = measured["arms"]["live_pos_fp16_intr0"]["mean_count"]["band_total"]
    prep = measured["vector_prep"]["total"]
    parts = [page_fragments(band, aligned=False) for band in range(8)]

    def replay(*, larger_first=False, checkpoint=False):
        rows = []
        for band, split in enumerate(parts[1:], 1):
            ordered = sorted(split, reverse=True) if larger_first else split
            first = tuned_pi_count(ordered[0])
            second = tuned_pi_count(ordered[1]) + extra_request_count if len(ordered) == 2 else 0
            first_wait = max(0, first - compute)
            second_wait = second
            tile = None
            if checkpoint and second:
                # A nominal first attempt, rounded up to the next tile. Guest
                # status must still confirm completion before it issues LEN.
                candidate = ceil((first + CHECKPOINT_MARGIN_COUNT) / (compute / CALLS))
                if candidate < CALLS:
                    tile = candidate
                    second_wait = max(0, tile * compute / CALLS + second - compute)
            rows.append(dict(band=band, issue_bytes=ordered, first_service=first,
                             second_service=second, checkpoint_after_tile=tile,
                             exposed_first_wait=first_wait, exposed_second_count=second_wait))
        work = dict(first_fill=tuned_pi_count(BAND_BYTES), concurrent_compute=7 * compute,
                    exposed_join_and_suffix=sum(r["exposed_first_wait"] + r["exposed_second_count"]
                                                for r in rows),
                    final_compute=compute)
        wall = sum(work.values())
        return dict(**work, wall=wall, with_prep=wall + prep, fills=rows)

    return dict(count_hz=TICK_HZ, prep_count=prep, extra_request_count=extra_request_count,
                request_count=sum(map(len, parts)), file_order=replay(),
                larger_first=replay(larger_first=True),
                file_order_checkpoint=replay(checkpoint=True),
                larger_first_checkpoint=replay(larger_first=True, checkpoint=True))


def checkpoint_controls(result, *, extra_request_count=0, band_counts=(8, BANDS)):
    """Freeze larger-first one-probe cost and byte-weighted miss sensitivities."""
    prior = tuned_dense_forecast(result, extra_request_count=extra_request_count)
    compute = prior["larger_first"]["final_compute"]
    cases = {}
    for bands in band_counts:
        first_fill = tuned_pi_count(BAND_BYTES)
        exposed = [first_fill]
        suffixes = []
        for index in range(1, bands):
            parts = sorted(page_fragments(index, aligned=False), reverse=True)
            first = tuned_pi_count(parts[0])
            exposed.append(max(0, first - compute))
            if len(parts) == 2:
                tile = ceil((first + CHECKPOINT_MARGIN_COUNT) / (compute / CALLS))
                service = tuned_pi_count(parts[1]) + extra_request_count
                suffixes.append(dict(band=index, tile=tile, suffix_service=service))
        fixed_wall = bands * compute + sum(exposed)
        suffix_total = sum(r["suffix_service"] for r in suffixes)
        serial_service = sum(tuned_pi_count(size) for index in range(bands)
                             for size in page_fragments(index, aligned=False))
        serial_service += len(suffixes) * extra_request_count
        scenarios = []
        for probe, tile_tax in ((64, 0), (256, 1), (1024, 4)):
            control = len(suffixes) * probe + bands * CALLS * tile_tax
            residuals = [
                min(r["suffix_service"], max(0, r["tile"] * compute / CALLS
                                             + probe + r["suffix_service"] - compute))
                for r in suffixes
            ]
            hit_residual = sum(residuals)
            missed_losses = sorted(r["suffix_service"] - remainder
                                   for r, remainder in zip(suffixes, residuals))
            for missed in sorted({0, 1, ceil(len(suffixes) / 10), len(suffixes)}):
                # A count of misses has ambiguous impact. Expose the cheapest
                # and costliest suffix sets for that count, with the same tiles.
                low = hit_residual + sum(missed_losses[:missed])
                high = hit_residual + sum(missed_losses[len(missed_losses) - missed:])
                scenarios.append(dict(probe_count=probe, per_tile_dispatch_count=tile_tax,
                                      control_count=control, missed=missed,
                                      exposed_suffix_range=[low, high],
                                      wall_range=[fixed_wall + control + low,
                                                  fixed_wall + control + high],
                                      exposed_pi_fraction_range=[(sum(exposed) + low) / serial_service,
                                                                 (sum(exposed) + high) / serial_service]))
        cases[bands] = dict(prep_count=prior["prep_count"], without_checkpoint=fixed_wall + suffix_total,
                            without_checkpoint_exposed_pi_fraction=(sum(exposed) + suffix_total) / serial_service,
                            total_pi_service=serial_service, suffixes=suffixes, scenarios=scenarios)
    return cases


def checkpoint_page_period(result, *, extra_request_count=0):
    """Expose the frozen one-probe rule and risk for every residue in one cart page period."""
    bands = PAGE_BYTES // gcd(BAND_BYTES, PAGE_BYTES)
    prior = tuned_dense_forecast(result, extra_request_count=extra_request_count)
    compute = prior["larger_first"]["final_compute"]
    projection = checkpoint_controls(result, extra_request_count=extra_request_count,
                                     band_counts=(bands,))[bands]
    # Separate timing stresses from the nominal tile calculation.
    fast_compute = 124_387  # fastest isolated band in the .18 capture
    slow_pi_ratio = 101_315 / tuned_pi_count(BAND_BYTES)  # .23 active-phase sensitivity
    probe = 256
    for row in projection["suffixes"]:
        band = row["band"]
        parts = page_fragments(band, aligned=False)
        first = tuned_pi_count(max(parts))
        second = row["suffix_service"]
        tile = row["tile"]
        at_probe = tile * compute / CALLS
        fast_probe = tile * fast_compute / CALLS
        row.update(cart_page_offset=(band * BAND_BYTES) % PAGE_BYTES, file_order_bytes=parts,
                   first_service=first, nominal_hit_margin=at_probe - first,
                   nominal_suffix_margin=compute - at_probe - probe - second,
                   active_fast_hit_margin=fast_probe - first * slow_pi_ratio,
                   active_fast_suffix_margin=fast_compute - fast_probe - probe
                   - tuned_pi_count(min(parts)) * slow_pi_ratio - extra_request_count)
    return dict(bands=bands, layout=layout(bands), compute_count=compute, fast_compute_count=fast_compute,
                slow_pi_ratio=slow_pi_ratio, probe_count=probe, **projection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="verified padded BREAK comparison")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--boot-receipt", action="store_true",
                      help="use the verified boot ABBA pipeline comparison instead")
    mode.add_argument("--tuned-dense", action="store_true",
                      help="forecast the eight dense tuned bands using the verified padded BREAK capture")
    mode.add_argument("--checkpoint-controls", action="store_true",
                      help="price dense tuned one-probe hit/miss and dispatch overhead scenarios")
    mode.add_argument("--checkpoint-page-period", action="store_true",
                      help="price all dense checkpoint residues in one cart page period")
    parser.add_argument("--extra-request-count", type=float,
                        help="extra launch/ack Count per second dense fragment")
    for option in ("pi-count", "launch", "join", "concurrent-pi-extra", "concurrent-compute-extra"):
        parser.add_argument("--" + option, type=float)
    args = vars(parser.parse_args())
    result = json.loads(args.pop("capture").read_text())
    boot_receipt = args.pop("boot_receipt")
    tuned_dense = args.pop("tuned_dense")
    checkpoint = args.pop("checkpoint_controls")
    page_period = args.pop("checkpoint_page_period")
    extra = args.pop("extra_request_count")
    result = result.get("result", result)
    prices = {key: value for key, value in args.items() if value is not None}
    if boot_receipt or tuned_dense or checkpoint or page_period:
        if prices:
            parser.error("generic forecast costs cannot be combined with a dense projection")
        project = (checkpoint_page_period if page_period else checkpoint_controls if checkpoint else
                   boot_receipt_projection if boot_receipt else tuned_dense_forecast)
        projection = project(result, **({"extra_request_count": extra} if extra is not None else {}))
    else:
        if extra is not None:
            parser.error("--extra-request-count requires a dense projection")
        projection = forecast(result, **prices)
    print(json.dumps(projection, indent=2))


if __name__ == "__main__":
    main()
