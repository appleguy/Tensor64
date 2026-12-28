"""Project full-allocation c128 service using the live positions of actual replies.

Each price curve is a separate sensitivity. Serial prefill includes the first
predicted ID. A stopped reply includes its LF or EOS exactly once. Time here
does not measure inference on a GPU or a console.
"""
import json
import math
from pathlib import Path


def workload(arms, curve, useful, successes=None):
    prefill, decode = [], []
    high = 0
    for arm in arms:
        p, n = arm["prompt"], arm["generated"]
        if min(p, n) < 1 or p + n > 128:
            raise ValueError("Expected nonempty prompt and reply within c128")
        prefill.append(curve["serial_prefill_ms"][str(p)])
        decode.extend(curve["decode_ms"][str(i)] for i in range(p + 1, p + n))
        high = max(high, p + n - 1)
    first, tail = math.fsum(prefill), math.fsum(decode)
    total = first + tail
    return dict(turns=len(prefill), live_max=high, post_prefill_steps=len(decode),
                serial_prefill_ms=first, decode_ms=tail, serial_total_ms=total,
                serial_prefill_ms_per_useful=first / useful if useful else None,
                decode_ms_per_useful=tail / useful if useful else None,
                serial_ms_per_useful=total / useful if useful else None,
                serial_ms_per_success=total / successes if successes else None)


def price_option(parser):
    parser.add_argument("--price", nargs=4, action="append", default=[],
                        metavar=("MODEL", "PROFILE", "FILE", "FIELD"),
                        help="Project (separately) e.g. s5 half fp16/price.json cases.S5")


def add_prices(rows, stats, prices):
    for name, profile, path, field in prices:
        curve = json.loads(Path(path).read_bytes())
        for key in field.split("."):
            curve = curve[key]
        record = stats[name]
        plans = record.setdefault("projections", {})
        if profile in plans:
            raise ValueError("Duplicate profile for one model")
        plans[profile] = workload((r["arms"][name] for r in rows.values()), curve,
                                  record["useful"], record.get("successful", record["useful"]))

