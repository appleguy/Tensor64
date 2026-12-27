"""Convert only measured compute and preparation spans to a chip master profile."""
import argparse
import json
from pathlib import Path
from statistics import mean


def profile(receipt, arm, repeat_second=False):
    if receipt["mode"] != "image_c" or not receipt["timing_usable"]:
        raise ValueError("use physical image C observations")
    selected = [c for c in receipt["cases"] if c["arm"] == arm]
    if not selected:
        raise ValueError("no matching profile")
    bands = len(selected[0]["consumer_spans"])
    if bands not in (56, 112) or (repeat_second and bands != 56):
        raise ValueError("expected a paired or full four-window profile")
    for c in selected:
        if [s["band"] for s in c["consumer_spans"]] != list(range(bands)):
            raise ValueError("missing band")
        if [s["after"] for s in c["gate_spans"]] != list(range(15, bands, 28)):
            raise ValueError("missing gated inputs")
    for i in range(bands):
        j = 28+i%28 if repeat_second else i
        compute = mean(c["consumer_spans"][j]["count"] for c in selected)
        gate = mean(sum(g["count"] for g in c["gate_spans"] if g["after"] == j) for c in selected)
        yield i, round(compute*64/30), round(gate*64/30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--arm", default="gated")
    p.add_argument("--repeat-second", action="store_true",
                   help="use second source consumer and gate times for both simulated bundles")
    args = p.parse_args()
    for row in profile(json.loads(args.input.read_text()), args.arm, args.repeat_second):
        print(*row)
