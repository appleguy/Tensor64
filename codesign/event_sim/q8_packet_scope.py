"""Disjoint sample windows in paired resident Q8 control paths.

Report the raw band and its instrumented neighbor separately. Stamps and
status reads may perturb both the CPU loop and the RDRAM arbitration.
A stage delta at a sparse sample is never multiplied into a head saving.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


ORDER = ("f0", "c0", "c1", "f1", "f1", "c1", "c0", "f0")
WINDOW = ("lo", "in_hi", "launch_hi", "reduce_hi", "wait_hi", "out_hi", "hi")
STAGES = ("sp_in", "launch", "reduce", "wait", "sp_out", "tail")


def intervals(t):
    edges = [t[k] for k in WINDOW]
    delta = [(b-a) & 0xffffffff for a, b in zip(edges, edges[1:])]
    total = sum(delta)
    if total >= 1 << 31 or not total:
        raise ValueError("reversed or empty sample interval")
    return dict(zip(STAGES, delta, strict=True), total=total)


def stats(values):
    return dict(n=len(values), mean=mean(values), median=median(values),
                minimum=min(values), maximum=max(values), positive=sum(x > 0 for x in values))


def matched(left, right):
    """Right minus left. Match on band in the same half and on tile."""
    if left["band"] != right["band"]:
        raise ValueError("mismatched band")
    samples = []
    for a, b in zip(left["samples"], right["samples"], strict=True):
        if a["tile"] != b["tile"]:
            raise ValueError("different tile")
        x, y = intervals(a), intervals(b)
        state = [f"{t['pi_in'] & 1}{t['pi_out'] & 1}" for t in (a,b)]
        samples.append(dict(tile=a["tile"], pi=state, left=x, right=y,
                            difference={k:y[k]-x[k] for k in x}))
    def wall(item, key):
        return item[key]["total"]
    lean = wall(right, "lean") - wall(left, "lean")
    scoped = wall(right, "scope") - wall(left, "scope")
    captured = sum(row["difference"]["total"] for row in samples)
    return dict(band=left["band"], left=left["pass"], right=right["pass"],
                lean=lean, scope=scoped, change_with_stamps=scoped-lean,
                sampled=captured, unsampled=scoped-captured, samples=samples)


def describe(pairs):
    rows = [s for p in pairs for s in p["samples"]]
    def summarize(group):
        return {k:stats([s["difference"][k] for s in group]) for k in (*STAGES, "total")}
    def group(key):
        return {v:summarize([r for r in rows if key(r)==v]) for v in sorted({key(r) for r in rows})}
    return dict(bands={k:stats([p[k] for p in pairs]) for k in
                       ("lean","scope","change_with_stamps","sampled","unsampled")},
                stages=summarize(rows), by_tile=group(lambda r:r["tile"]),
                by_busy=group(lambda r:"/".join(r["pi"])),
                by_band={b:summarize([s for p in pairs if p["band"]==b for s in p["samples"]])
                         for b in sorted({p["band"] for p in pairs})})


def score(record):
    if record.get("mode") != "image_c" or not record.get("timing_usable"):
        raise ValueError("need physical profile")
    rows = record["cases"]
    index = {(r["pass"],r["band"]):r for r in rows}
    expected = {(p,b) for p in range(len(ORDER)) for b in (3,8)}
    if (len(index)!=len(rows) or set(index)!=expected
            or any(ORDER[p]!=r["arm"] for (p,b),r in index.items())):
        raise ValueError("missing or repeated packet arm")
    metrics = {}
    controls = {}
    for arm in dict.fromkeys(ORDER):
        group = [r for r in rows if r["arm"]==arm]
        for typ in ("lean","scope"):
            metrics[arm+"_"+typ] = mean(r[typ]["total"] for r in group)
        metrics[arm+"_stamp_change"] = metrics[arm+"_scope"]-metrics[arm+"_lean"]
        tiles = [s for r in group for s in r["samples"]]
        controls[arm] = dict(
            busy=dict(Counter(f"{t['pi_in'] & 1}{t['pi_out'] & 1}" for t in tiles)),
            stage={k:stats([intervals(t)[k] for t in tiles]) for k in (*STAGES,"total")},
            stack=sorted({r[typ]["stack"] for r in group for typ in ("lean","scope")}))
    cases = {}
    for name, left, right in (("quiet","f0","c0"), ("overlap","f1","c1"),
                              ("f_pi","f0","f1"), ("c_pi","c0","c1")):
        pairs = []
        for begin in (0,4):
            i, j = [ORDER.index(label,begin,begin+4) for label in (left,right)]
            for b in (3,8):
                pairs.append(matched(index[i,b],index[j,b]))
        summary = describe(pairs)
        for field in ("stages","bands"):
            for k, v in summary[field].items():
                metrics[f"{name}_{field}_{k}"] = v["mean"]
        cases[name] = dict(left=left, right=right, pairs=pairs, summary=summary)
    for k in ("lean","scope"):
        metrics[k+"_interaction"] = metrics["overlap_bands_"+k] - metrics["quiet_bands_"+k]
    return dict(metrics=metrics, controls=controls, contrasts=cases,
                scope="Right minus left in Count. Positive C-F means F is faster. "
                      "PI status records DMA busy around only the sampled tile. "
                      "Scope contains instrumentation. Lean bands have no tile samples.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.input.read_bytes()))
    args.metrics.write_text(json.dumps(result["metrics"], allow_nan=False, indent=2)+"\n")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
