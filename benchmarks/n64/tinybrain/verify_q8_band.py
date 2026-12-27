"""Check a captured Q8 band log offline. Count values stay in the source clock."""

import argparse
import json
import math
import sys
from statistics import mean


ORDER = ("runtime_pack", "preinterleaved", "preinterleaved", "runtime_pack")
STAGES = ("quant", "setup_cache", "repack_and_wb", "sp_in", "run_wait",
          "sp_out", "reduce", "winner")
SUMS = (524288, -520192, 2048, 0, -55296, -18432, -14336, 22528)


def verify(lines):
    """Validate the signed fixture and match each ABBA sample to its Count split."""
    rows = (line.strip().split(",") for line in lines if line.startswith("Q8,"))

    def read(kind, **expected):
        row = next(rows, None)
        if not row or row[1] != kind:
            raise ValueError(f"expected Q8,{kind}, got {row}")
        fields = dict(item.split("=", 1) for item in row[2:])
        if len(fields) != len(row) - 2:
            raise ValueError(f"duplicate field in {kind}")
        for name, value in expected.items():
            if fields.get(name) != str(value):
                raise ValueError(f"{kind} expected {name}={value}, got {fields.get(name)}")
        return fields

    for lane, value in enumerate(SUMS):
        read("BLOCK", lane=lane, sum=value, expected=value)
    read("BLOCK_END", calls=1, errors=0)
    band = read("BAND", calls=48, block_sums=3072, logits=128, errors=0,
                integer_winner=80, float_winner=80)
    for name in ("max_float_error", "relative_rms"):
        error = float(band.get(name, "nan"))
        if not math.isfinite(error) or error < 0:
            raise ValueError(f"missing or invalid {name}")
    samples = {arm: [] for arm in ORDER}
    for index, arm in enumerate(ORDER):
        key = {"arm": arm, "pass": index}
        read("TIMED_CHECK", **key, calls=48, logits=128, winner=80, errors=0)
        row = read("COUNT", **key)
        counts = {name: int(row.get(name, -1)) for name in (*STAGES, "total")}
        if min(counts.values()) < 0 or not 0 < counts["total"] < 2**32:
            raise ValueError(f"missing or invalid Count on pass {index}")
        if any(not counts[k] for k in STAGES if k != "repack_and_wb"):
            raise ValueError(f"empty timed stage on pass {index}")
        if sum(counts[name] for name in STAGES) != counts["total"]:
            raise ValueError(f"stage sum differs from total on pass {index}")
        if bool(counts["repack_and_wb"]) != (arm == "runtime_pack"):
            raise ValueError(f"unexpected repack cost on pass {index}")
        samples[arm].append(counts)
    read("EXPORT", tiles=48, disk_bytes=104448, code_bytes=98304, scale_bytes=6144,
         sums=3072, errors=0)
    read("END", **{"pass": 1}, errors=0)
    if next(rows, None):
        raise ValueError("multiple Q8 captures in one log")
    return {arm: {"totals": [r["total"] for r in records],
                  "mean_count": {k: mean(r[k] for r in records) for k in records[0]}}
            for arm, records in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=argparse.FileType("r"), default=sys.stdin)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.log), indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
