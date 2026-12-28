"""Transfer paired read clocks to exact-width native V8 sector callbacks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from .v8_sd_answer import Sectors, stages

WIDTHS = (204, 158, 25)
MODULUS = 256


def read_pairs(score):
    result = {}
    for width in WIDTHS:
        pairs = score["shapes"][str(width)]["pairs"]
        offsets = set()
        for row in pairs:
            if (row["n"] != width or row["direct"] <= 0 or row["staged"] <= 0
                    or row["saved"] != row["direct"] - row["staged"] or row["off"] in offsets):
                raise ValueError(f"invalid measured {width}-sector pair")
            offsets.add(row["off"])
        if len(pairs) != 4 or offsets != {0, 256, 512, 768}:
            raise ValueError(f"incomplete measured {width}-sector fixture")
        result[width] = pairs
    return result


def fold(rows, pairs, widths, fixture_lba):
    counts = {width: sum(count for (n, _), count in rows.items() if n == width)
              for width in widths}
    centers = {key: sum(counts[n] * mean(r[key] for r in pairs[n]) for n in widths)
               for key in ("direct", "staged", "saved")}
    def delta(stat):
        return sum(counts[n] * stat(r["saved"] for r in pairs[n]) for n in widths)

    covered = sum(counts.values())
    sectors = sum(n * count for n, count in counts.items())
    absolute = sum(n * count for (n, _), count in rows.items())
    # Placement is unknown. All fixture repetitions start on the same phase.
    phase = [[sum(rows.get((n, (fixture_lba-base) % MODULUS), 0) for n in widths),
              sum(n * rows.get((n, (fixture_lba-base) % MODULUS), 0) for n in widths)]
             for base in range(MODULUS)]
    return dict(count_by_size=counts, calls=covered, sectors=sectors,
                deferred_calls=sum(rows.values())-covered, deferred_sectors=absolute-sectors,
                mean_count=centers, paired_median_saved_count=delta(median),
                paired_edge_saved_count=[delta(min),delta(max)],
                phase_matches_by_model_base_mod256=phase)


def price(census, physical, inputs, fixture_lba):
    pairs = read_pairs(physical)
    hz = physical["hz"]
    if hz != 46875000:
        raise ValueError("unexpected Count clock")
    disk = Sectors()
    rows = defaultdict(Counter)
    geometry = defaultdict(Counter)
    for request, _ in stages(*inputs):
        for kind, sector, count, _ in disk.read(request):
            if count:
                if count in WIDTHS and kind != "direct":
                    raise ValueError("measured geometry also appears in a bounce")
                for label in (request.stage, "all"):
                    rows[label][count,sector%MODULUS] += 1
                    if count in WIDTHS:
                        geometry[label][count, sector] += 1
    result = {}
    for label, hist in rows.items():
        saved = census["original"][label]["all"]
        if (sum(hist.values()) != saved["sector_calls"] or
                sum(n*k for (n,_),k in hist.items()) != saved["sectors"]):
            raise ValueError(f"native census changed for {label}")
        result[label] = dict(all_three=fold(hist,pairs,WIDTHS,fixture_lba),
                             large_only=fold(hist,pairs,WIDTHS[:2],fixture_lba))
        result[label]["native_file_start_histogram"] = {
            n: {lba: k for (width,lba),k in sorted(geometry[label].items()) if width == n}
            for n in WIDTHS}
    receipt = dict(hz=hz, cases=result, pairs=pairs,
                   fixture_start_mod256=fixture_lba%MODULUS,
                   scope="conditional exact widths; counts only for adjacent unmeasured sizes")
    for arm in ("all_three", "large_only"):
        row = result["all"][arm]
        receipt.setdefault("metrics", {}).update({
            f"{arm}_priced_calls": row["calls"],
            f"{arm}_priced_sectors": row["sectors"],
            f"{arm}_mean_saved_seconds": row["mean_count"]["saved"]/hz,
            f"{arm}_median_saved_seconds": row["paired_median_saved_count"]/hz,
            f"{arm}_edge_low_saved_seconds": row["paired_edge_saved_count"][0]/hz,
            f"{arm}_edge_high_saved_seconds": row["paired_edge_saved_count"][1]/hz,
        })
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("census","physical","tape","routes"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--fixture-lba", type=int, required=True)
    args = cli.parse_args()
    census = json.loads(args.census.read_text())
    physical = json.loads(args.physical.read_text())
    inputs = (args.tape.read_text(),args.routes.read_text(),census["prompt"],census["vocabulary"])
    print(json.dumps(price(census,physical,inputs,args.fixture_lba),indent=2))


if __name__ == "__main__":
    main()
