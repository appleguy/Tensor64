"""Reduce isolated packed PI receipts, keeping physical samples and weighted plans separate."""
import argparse
import json
from pathlib import Path

if __package__:
    from .packed_receipt import PACKETS, PLAN, validate
else:
    from packed_receipt import PACKETS, PLAN, validate


HZ = 46_875_000


def envelope(pair):
    return dict(bytes=pair[0]["bytes"], lower=min(r["lower"] for r in pair),
                upper=max(r["upper"] for r in pair),
                forward=pair[0]["upper"], reverse=pair[1]["upper"])


def difference(a, b):
    return dict(bytes=a["bytes"]-b["bytes"], lower=a["lower"]-b["upper"],
                upper=a["upper"]-b["lower"], forward=a["forward"]-b["forward"],
                reverse=a["reverse"]-b["reverse"])


def score(lines):
    cases = validate(lines)["cases"]
    packets = {}
    metrics = dict(cases=len(cases), max_gap_count=max(r["idle_gap"] for r in cases))
    for name, page, size in PACKETS:
        ids = [i for i, p in enumerate(PLAN) if p[1] == name]
        rows = [envelope([cases[i], cases[31-i]]) for i in ids]
        row = dict(page=page, valid=rows[0], sector=rows[-1])
        if len(ids) == 2:
            row["padded_minus_valid"] = difference(rows[-1], rows[0])
        packets[name] = row
        for key in ("valid", "sector", "padded_minus_valid"):
            if key in row:
                for field in ("bytes", "lower", "upper"):
                    metrics[f"{name}_{key}_{field}"] = row[key][field]

    def price(key, *parts):
        return {field: sum(count*packets[name][key][field] for count, name in parts)
                for field in ("bytes", "lower", "upper", "forward", "reverse")}

    # Two equivalent 32,000-row layouts. Each packet starts on a sector.
    # The kernel's order or trailer geometry can impose further constraints.
    plans = {}
    for key in ("valid", "sector"):
        strip = price(key, (307, "q6_head104"), (1, "q6_tail72"))
        wide = price(key, (250, "q6_head128"))
        if key == "valid" and not strip["bytes"] == wide["bytes"] == 20_160_000:
            raise ValueError("head coverage")
        plans[key] = dict(strip=strip, wide=wide, strip_minus_wide=difference(strip, wide))
        for name, values in plans[key].items():
            metrics[f"plan_{key}_{name}_bytes"] = values["bytes"]
            for field in ("lower", "upper"):
                metrics[f"plan_{key}_{name}_{field}_s"] = values[field]/HZ
    return dict(hz=HZ, physical=packets, weighted_head=plans, metrics=metrics, samples=cases,
                scope="Paired isolated boot PI. Weighted plans exclude SD, compute, setup outside "
                      "the DMA bracket, and other addresses. No token gain inferred.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.receipt.read_text()), indent=2))
