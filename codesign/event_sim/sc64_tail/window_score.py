"""Price and then measure Image C SD service in a fixed, split PI calendar.

Use the recorded list post as time zero. A raw DAT/DMA close only grants
visibility after a legal HEAD read. All internal timestamps are N64 Count.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from ..v6_schedule import profiles, TICK_HZ
from ..v6_prefetch import windows

MS = TICK_HZ / 1000
DEADLINE = 2252109
SECOND = 1610483
ARMS = "c7 r7 j7 j8 r8 c8 c8 r8 j8 j7 r7 c7".split()


def predict(root, budget):
    if budget["window"] != DEADLINE:
        raise ValueError("transport calendar has changed")
    services = profiles(*(read(root / f"chain-resident{suffix}-measured/comparison.json")
                          for suffix in ("-watch", "")))
    records = {}
    for service, example in zip(services, budget["layers"][0]["profiles"], strict=True):
        releases = [windows(service, i)["raw"] for i in range(1, 9)]
        if (service.name != example["name"] or
                [v + service.visibility for v in releases[:7]] != [j["visible"] for j in example["jobs"]]):
            raise ValueError("does not reproduce .45.7")
        records[service.name] = {}
        for n in (7, 8):
            raw = releases[n-1]
            records[service.name][str(n)] = {
                "raw": raw, "ends": releases[:n], "visibility": service.visibility,
                "slack": DEADLINE - raw - service.visibility, "head": n,
                "margin": (DEADLINE-service.visibility) / raw - 1,
            }
    return dict(origin="TAIL post end", units="Count except fractional margin",
                controls=records, second=SECOND, observe=DEADLINE, issue=0,
                hypothesis="Same raw law for adjacent, route-shaped and A/F jumps. "
                           "PI bands 0..21 and 22..31 finish by 1047420 and 2086583. "
                           "No source-distance term. Both lengths fit the first legal read.",
                pi_ends=[1047420, 2086583])


def measure(c, prediction, *, issued=None):
    n = int(c["case"][1]) if issued is None else issued
    trace = c["trace"]
    if (trace["problems"] or trace["lost"] or trace["full"] or trace["error_seen"] or
            len(trace["jobs"]) != n or len(c["pi"]) != 43 or len(c["pages"]) != n):
        raise ValueError("trace or job identity incomplete")
    jobs = trace["jobs"]
    bounds = [[v-c["post_count"] for v in j["endpoint_count"]] for j in jobs]
    ends = [round(mean(b)) for b in bounds]
    if not 0 < min(ends) or any(a >= b for a, b in zip(ends, ends[1:])):
        raise ValueError("bad release order")
    first = c["first_sample"]
    final = c["last_sample"]
    pi = c["pi"]
    # LEN may complete after the last observed busy sample. Preserve bracket width.
    trains = [dict(start=p[0]["launch_lo"], end=p[-1]["join_hi"],
                   span=p[-1]["join_hi"]-p[0]["launch_lo"],
                   dma_lo=sum(f["join_lo"] - f["launch_hi"] for f in p if f["status"] & 3),
                   dma_hi=sum(f["join_hi"] - f["len_lo"] for f in p),
                   busy=sum(bool(f["status"] & 3) for f in p)) for p in (pi[:29], pi[29:])]
    # A loose structural bound on transfer duration is not a PI utilization estimate.
    r = dict(case=c["case"], jobs=n, stage=c["stage_count"], post=c["post_count"],
             ends=ends, bounds=bounds, raw=ends[-1],
             dat=sum(j["dat_ns"] for j in jobs)*TICK_HZ/1e9,
             gaps=sum(j["gap_ns"] or 0 for j in jobs)*TICK_HZ/1e9,
             first_pi=trains[0]["start"], first_done=c["first_done"],
             second_pi=trains[1]["start"], second_done=c["second_done"],
             first_error=c["first_done"]-prediction["pi_ends"][0],
             second_error=c["second_done"]-prediction["pi_ends"][1], trains=trains,
             first_sample=first, first_head=c["first_head"], polls=c["poll_total"],
             head=final, elapsed=c["wall_count"], margin=first-ends[-1],
             lag=final-ends[-1], late=first-prediction.get("observe", DEADLINE),
             retry=final-(c["polls"][0]["hi"]-c["post_count"]),
             lba=[p["lba"] for p in c["pages"]])
    for name, control in prediction["controls"].items():
        r["error_"+name] = r["raw"] - control[str(n)]["raw"]
    return r


def score(capture, forecast):
    if (capture["mode"] != "image_c" or not capture["trace_usable"] or not capture["timing_usable"] or
            [c["case"] for c in capture["cases"]] != [f"{a}_{i}" for i, a in enumerate(ARMS)]):
        raise ValueError("need the twelve matching physical arms")
    rows = [measure(c, forecast) for c in capture["cases"]]
    pairs = {}
    media = {}
    for k in sorted(set(ARMS)):
        pair = [r for r in rows if r["case"][:2] == k]
        means = {f: mean(r[f] for r in pair) for f, v in pair[0].items() if isinstance(v, (float, int))}
        means["worst_slack"] = min(r["first_sample"]-r["bounds"][-1][1] for r in pair)
        means["first_poll_successes"] = sum(r["first_head"] == r["jobs"] for r in pair)
        means["repeat_delta"] = pair[1]["raw"] - pair[0]["raw"]
        pairs[k] = means
        # Preserve repeats for sensitivity. Pair alignment across page counts is by order only.
        media.setdefault(k[0], {})
        for name, r in zip(("resident1", "resident6"), pair, strict=True):
            media[k[0]].setdefault(name, {})[k[1]] = r["ends"]
    for k, p in pairs.items():
        for key in ("raw", "dat", "gaps", "head", "first_done", "second_done"):
            p[key+"_minus_contiguous"] = p[key]-pairs["c"+k[1]][key]
    return dict(units="Count unless identified", cases=rows, pairs=pairs, media=media,
                limits="Physical SD orders over real PI byte trains. Fixed launch windows. "
                       "No model computation, demand switch, or consumption of speculative data.")


def read(p):
    return json.loads(p.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--predict", type=Path, help="saved v6 token.json, with receipts root as data")
    group.add_argument("--score", type=Path, help="forecast JSON, with decoded comparison as data")
    ap.add_argument("--metrics", type=Path)
    args = ap.parse_args()
    if args.predict:
        result = predict(args.data, read(args.predict))
        metrics = {f"{name}_{n}_{k}": v for name, arms in result["controls"].items()
                   for n, row in arms.items() for k, v in row.items() if isinstance(v, (int, float))}
    else:
        result = score(read(args.data), read(args.score))
        metrics = {f"{arm}_{k}": v for arm, row in result["pairs"].items() for k, v in row.items()}
    if args.metrics:
        args.metrics.write_text(json.dumps(metrics, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
