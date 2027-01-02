"""Freeze the one-refill DMA phase sweeps in Count ticks, without a hardware log."""
import argparse
import csv
from itertools import product
from pathlib import Path

RCP_PER_COUNT = 4 / 3
SIZES = {128: 40, 256: 64, 2048: 320}


def phases(size):
    return (*range(0, min(SIZES[size], 64) + 1, 2), *range(68, SIZES[size] + 1, 4))


def curve(direction, same_bank, size, phase, turn, *, cached=False):
    # Count the 128 B commands in a turn. Only the first command opens a row.
    hit = 21 if direction == "read" else 17
    opening = (5 if direction == "read" else 7) if same_bank else 0
    cpu_issue = phase * RCP_PER_COUNT
    ready = 0
    chunks = range(0, size, turn)
    for offset in chunks:
        ready += min(turn, size - offset) // 128 * hit
        if offset == 0:
            ready += opening
        if ready >= cpu_issue:
            break
    solo_end = size // 128 * hit + opening
    if cached:
        return 0, round(solo_end / RCP_PER_COUNT, 3)
    # The issued CPU request precedes the following SP turn. If both
    # arrive on the same edge the CPU wins the tie.
    wait = min(max(ready - cpu_issue, 0), max(solo_end - cpu_issue, 0))
    refill_wire = 18 + (5 if same_bank else 0)
    sp_end = solo_end + (refill_wire + opening if ready < solo_end else 0)
    return round((wait + refill_wire + 7) / RCP_PER_COUNT, 3), round(sp_end / RCP_PER_COUNT, 3)


def predict(output):
    with Path(output).open("w") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("sp", "bank", "bytes", "requested_count", "nominal_cpu_issue_count",
                         "control", "cpu_over_cached_128", "sp_end_128",
                         "cpu_over_cached_256", "sp_end_256"))
        for control, cpu in (("quiet_cache", 0), ("quiet_refill", 18.75), ("quiet_dirty", 18.75)):
            writer.writerow(("off", "-", 128, 0, "-", control, cpu, "-", cpu, "-"))
        for direction, bank, size in product(("read", "write"), ("same", "other"), SIZES):
            for delay, cached in [(0, True), *((phase, False) for phase in phases(size))]:
                nominal = delay + 3
                writer.writerow((direction, bank, size, delay, nominal,
                                 "cached" if cached else "refill",
                                 *curve(direction, bank == "same", size, nominal, 128, cached=cached),
                                 *curve(direction, bank == "same", size, nominal, 256, cached=cached)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    predict(parser.parse_args().output)
