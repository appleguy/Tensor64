"""Resolve the archived b18 callback indices against the actual cart-offset map.

No I/O to a cartridge. Ordinals are logical model callbacks, not observed
clocks or permission to overwrite a published source.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

from ..v8_sd_profile import callbacks, stages, verify_census

PAGE, SECTOR, PI = 0x20000, 512, 0x10000000
GRANT = [0x00800000, 0x03800000]
SCRATCH = [0x02000000, 0x02020000]
PHASES = ("prefill", "decode1", "decode2", "decode3")


def resolve(manifest, rows, lba):
    if (manifest["conditional_grant"] != GRANT or manifest["scratch"] != SCRATCH
            or manifest["page_B"] != PAGE or manifest["file_B"] != 239386336):
        raise ValueError("wrong .359 grant")
    spans = manifest["manifest"]
    by_key = {(s["file_sector"], s["sectors"]): s for s in spans}
    if len(by_key) != len(spans) or len(spans) != 394:
        raise ValueError("duplicate or missing span")
    previous = GRANT[0]
    for s in sorted(spans, key=lambda item: item["offset"]):
        a = s["offset"]
        b = a+s["sectors"]*SECTOR
        if (not previous <= a < b <= GRANT[1] or a % SECTOR
                or a//PAGE != (b-1)//PAGE or a//PAGE*PAGE in SCRATCH):
            raise ValueError("invalid cart lease")
        if (not 2 <= s["sectors"] <= 254 or s["file_sector"] < 0
                or (s["file_sector"]+s["sectors"]-1)*SECTOR >= manifest["file_B"]):
            raise ValueError("invalid file range")
        previous = b
    observations = defaultdict(dict)
    local = defaultdict(int)
    for r in rows:
        n = local[r.phase]
        local[r.phase] += 1
        key = r.file_sector, r.sectors
        if key not in by_key:
            continue
        if r.item != by_key[key]["item"] or r.kind != "direct" or r.phase in observations[key]:
            raise ValueError("unexpected use of a pinned source")
        observations[key][r.phase] = r.index, n
    if local["decode1"] != 964:
        raise ValueError("unexpected first decode")
    for index, s in enumerate(spans):
        key = s["file_sector"], s["sectors"]
        events = observations[key]
        if tuple(events) != PHASES:
            raise ValueError(f"wrong lifetime {key}")
        a = s["offset"]
        b = a+s["sectors"]*SECTOR
        yield dict(pin=index, item=s["item"], file_sector=key[0], sectors=key[1],
                   archived_lba=lba+key[0], cart_lo=f"0x{a:08x}", cart_hi=f"0x{b:08x}",
                   pi_lo=f"0x{a+PI:08x}", pi_hi=f"0x{b+PI:08x}",
                   acquire_for_cb=events["prefill"][0], decode1_cb=events["decode1"][0],
                   decode1_local=events["decode1"][1], decode2_cb=events["decode2"][0],
                   last_use_cb=events["decode3"][0])


def observed_lifetimes(pins, capture):
    """Match by backing, not dispatch order. Trace addresses are scratch."""
    trace = capture["token_trace"]
    if (not capture["timing_usable"] or trace["schema"] != "tbtp-observed-v1"
            or not trace["waits"]["complete"]):
        raise ValueError("no observed token")
    staged = defaultdict(list)
    for req in trace["requests"]:
        if req["rail"] == 0:
            staged[req["lba"], req["sectors"]].append(req)
    for pin in pins:
        matches = staged[pin["archived_lba"], pin["sectors"]]
        if len(matches) != 1:
            raise ValueError(f"pin {pin['pin']} has {len(matches)} matching staged requests")
        req, = matches
        t = req["ticks"]
        use = req["use"]
        if not (trace["trace"]["lo"] <= t["sd_lo"] <= t["sd_result"]
                <= t["pi_lo"] <= t["pi_join"] <= use["lo"] <= use["hi"]
                <= use["last"] <= trace["trace"]["hi"]):
            raise ValueError("inconsistent source or last use")
        counts = {"count_"+name: value for name, value in t.items()}
        yield dict(**pin, observed_id=req["id"], scratch_pi=f"0x{req['cart']:08x}",
                   observed_dram=f"0x{req['dram']:08x}", **counts, use_lo=use["lo"],
                   use_hi=use["hi"], observed_last=use["last"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("residency", type=Path, help="directory with .348 identity and guest/map.json")
    cli.add_argument("--archived-lba", type=int, required=True)
    cli.add_argument("--trace-log", type=Path, help="optional .386 USB log, use /dev/stdin for a stream")
    args = cli.parse_args()
    load = lambda p: json.loads(p.read_text())
    data = load(args.residency/"tracking-identity.json")
    census, _, tape, routes, *_ = map(Path, data["inputs"])
    original = load(census)
    rows = list(callbacks(stages(tape.read_text(), routes.read_text(), "b18", original["vocabulary"])))
    verify_census(original, rows)
    resolved = list(resolve(load(args.residency/"guest/map.json"), rows, args.archived_lba))
    if args.trace_log:
        from scripts.tinybrain_token_trace_log import verify
        resolved = list(observed_lifetimes(resolved, verify(args.trace_log.read_text().splitlines())))
    writer = csv.DictWriter(sys.stdout, fieldnames=resolved[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(resolved)


if __name__ == "__main__":
    main()
