"""Run and score the independent dense-PI and SD-write pin experiment."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

if __package__:
    from .analyze import COUNT_PER_TICK as C, HYBRID, check, parse
    from .publication import card_service
else:
    from analyze import COUNT_PER_TICK as C, HYBRID, check, parse
    from publication import card_service


SIZE = 104448
PAGE = 131072
GAPS = (450, 350, 650)


def pieces(band):
    length = min(SIZE, PAGE - (band*SIZE) % PAGE)
    result = [(0, length)]
    if length < SIZE:
        result.append((length, SIZE-length))
    return sorted(result, key=lambda item: -item[1])


def host_costs(case):
    """Leave PI service out of the profile, including the first blocking fill."""
    bands, probes = case["bands"], {p["band"]: p for p in case["probes"]}
    check(case["mode"] == "retimed" and case["ok"] == 1 and len(bands) == 64
          and len(probes) == len(case["probes"]) == 50 and all(p["result"] == "hit" for p in probes.values()),
          "need an all-hit retimed calibration")
    rows = []
    for i, band in enumerate(bands):
        parts = band["parts"]
        check(band["band"] == i and [(p["offset"], p["bytes"]) for p in parts] == pieces(i)
              and (i in probes) == (len(parts) == 2), "incorrect dense layout")
        start = parts[0]["len_lo"]
        if i == 0:
            # Busy until initial PI completion. Allow a short ACK, not the
            # elapsed duration of the measured wait, on top of pin service.
            rows.append((start, 0, 0, 0, 0, 0, 20))
            continue
        prev = bands[i-1]
        check(not (parts[-1]["join_status"] & 3), "calibration contains an exposed later PI")
        probe = probes.get(i)
        rows.append((start-prev["join_hi"], prev["compute_lo"]-start,
                     prev["compute_hi"]-prev["compute_lo"],
                     probe["lo"]-prev["compute_lo"] if probe else 0,
                     parts[1]["len_lo"]-probe["lo"] if probe else 0,
                     parts[-1]["join_lo"]-prev["compute_hi"],
                     parts[-1]["join_hi"]-parts[-1]["join_lo"]))
    check(min(min(row) for row in rows) >= 0 and all(0 <= r[3] <= r[2] for r in rows),
          "inconsistent host timing")
    return rows, case["total"]-bands[-1]["join_hi"]


def calibrate(chain, head):
    latencies = card_service(chain, "chain", windows=4)[:33]
    check(head["timing_usable"] and head["mode"] == "image_c" and head["timing_scope"] == "band",
          "invalid separate dense control")
    return settings(latencies, [case for case in head["cases"] if case["mode"] == "retimed"])


def serial_calibration(comparison):
    """Same-binary diagnostic. Only the two serial controls supply work."""
    check(comparison["timing_usable"] and comparison["trace_usable"]
          and comparison["mode"] == "image_c", "invalid mixed measurement")
    controls = [case for case in comparison["cases"] if case["arm"] == "serial"]
    check([c["case"] for c in controls] == ["serial0", "serial3"]
          and all(c["guest_count"] < c["dense_start"] and
                  [j["job"] for j in c["trace"]["jobs"]] == list(range(33))
                  for c in controls), "need complete non-overlapping controls")
    latencies = [round((median(c["trace"]["jobs"][i]["dat_ns"] for c in controls)
                        -22030-(sectors-1)*20940)/20)
                 for i, sectors in enumerate(HYBRID*3)]
    return settings(latencies, [c["dense"] for c in controls])


def settings(latencies, cases):
    left, right = [host_costs(case) for case in cases]
    rows = [[round((x+y)/(2*C)) for x, y in zip(a, b, strict=True)]
            for a, b in zip(left[0], right[0], strict=True)]
    return dict(latencies=latencies, rows=rows, drain=round((left[1]+right[1])/(2*C)))


def prepare(folder, config, name="mixed.txt"):
    content = "".join(f"{i} {n}\n" for i, n in enumerate(config["latencies"]))
    content += "".join(" ".join(map(str, (i, *row)))+"\n" for i, row in enumerate(config["rows"]))
    (folder/name).write_text(content+str(config["drain"])+"\n")


def entries(lines, tag):
    return [tuple(map(int, line.split(",")[1:])) for line in lines if line.startswith(tag+",")]


def decode(lines, config, gap, overlap):
    result = parse(lines, guest=True)
    plan = result["plan"]
    arm, = result["arms"]
    check(plan["jobs"] == 33 and plan["pi_gap"] == gap and plan["scale"] == 32
          and entries(lines, "MIX_LAT") == list(enumerate(config["latencies"])), "incorrect mixed input")
    (which, origin, post, count, total), = entries(lines, "MIX_CASE")
    (begin, end, chunks, hits, busy), = entries(lines, "MIX_DENSE")
    check(which == int(overlap) and 0 < post <= begin < end <= total and 0 < count <= 5000,
          "invalid case or PI schedule")
    polls = entries(lines, "GW_POLL")
    check(len(polls) == count and polls[-1][4] == 33 and polls[0][1] == (end if overlap else post)
          and ((post == begin and polls[-1][2] == total) if overlap else
               (polls[-1][2] == begin and end == total)), "polls overlap head")
    previous, cutoff = 0, -1
    for kind, lo, hi, old, observed, sent in polls:
        check(kind == 0 and old == previous and previous <= observed <= sent == 33 and
              cutoff < lo < hi and (cutoff < 0 or lo-cutoff == 5000), "invalid poll")
        if observed:
            check(arm["internal"][observed-1]["status"] <= origin+hi, "poll sees future status")
        if observed < 33:
            check(arm["internal"][observed]["status"] >= origin+lo, "poll misses visible status")
        cutoff, previous = hi, observed
    data = entries(lines, "MIX_PI")
    joins = entries(lines, "MIX_JOIN")
    check(len(data) == chunks == 114 and len(joins) == 64 and hits+busy == 50
          and arm["pi_words"] == 64*SIZE//2, "missing transfer")
    pos, last, misses, late = 0, begin, [], []
    for i, ((idx, low, high, probe, after_first, hit, stop), row) in enumerate(
            zip(joins, config["rows"], strict=True)):
        pre, skew, work, check_at, second, join, ack = row
        requests = pieces(i)
        first = last+pre
        check(idx == i and (low, high, probe) == (first+skew, first+skew+work, first+skew+check_at),
              "dense host service mismatch")
        for order, (off, size) in enumerate(requests):
            band, part, offset, length, start, finish = data[pos]
            pos += 1
            check((band, part, offset, length) == (i, order, off, size) and start == first < finish,
                  "wrong fragment or launch time")
            if order == 0:
                check(finish == after_first and hit == int(len(requests) == 2 and finish <= probe),
                      "checkpoint outcome disagrees with completion")
                if len(requests) == 2 and not hit:
                    misses.append(i)
                first = (probe if hit else max(high+join, finish))+second
        if i and finish > high+join:
            late.append(i)
        check(stop == max(high+join, finish)+ack, "incorrect exposed PI")
        last = stop
    check(last+config["drain"] == end and len(misses) == busy, "incorrect dense drain")
    for job, lat, sectors in zip(arm["jobs"], config["latencies"], HYBRID*3, strict=True):
        check(abs(job["dat_ns"]-(22030+20940*(sectors-1)+20*lat)) <= 20, "wrong card service")
    raw = max(arm["internal"][-1][k] for k in ("dat", "dma"))-origin
    status = arm["internal"][-1]["status"]-origin
    summary = dict(wall=total*C, head=(end-begin)*C, raw=raw*C, status=status*C,
                   guest=cutoff*C, observed_lag=(cutoff-raw)*C, post=post*C, polls=count,
                   hits=hits, busy=busy, late=len(late), minfill=arm["minfill"],
                   collector_max=max(row["collect_ticks"] for row in arm["jobs"]),
                   collector_sum=sum(row["collect_ticks"] for row in arm["jobs"]))
    return dict(summary=summary, misses=misses, late=late, jobs=arm["jobs"],
                raw_ends=[(max(r["dat"], r["dma"])-origin)*C for r in arm["internal"]],
                observations=polls, joins=joins, fragments=data, plan=plan)


def analyze(folder, config):
    runs, metrics = {}, {}
    streamed = iter(sys.stdin) if str(folder) == "-" else None
    for gap in GAPS:
        pair = {}
        for label in ("serial", "overlap"):
            name = f"{label}_{gap}"
            if streamed is None:
                lines = (folder/(name+".log")).read_text().splitlines()
            else:
                lines = []
                for line in streamed:
                    lines.append(line.rstrip())
                    if line.startswith("SDTAIL_DONE,"):
                        break
            run = runs[name] = decode(lines, config, gap, label == "overlap")
            pair[label] = run["summary"]
            metrics.update({name+"_"+k: v for k, v in run["summary"].items()})
        for key in ("wall", "raw", "head", "status", "guest"):
            metrics[f"serial_less_overlap_{gap}_{key}"] = pair["serial"][key]-pair["overlap"][key]
    if streamed is not None:
        check(not any(line.startswith(("SD", "MIX_", "GW_POLL,")) for line in streamed),
              "unexpected trailing run")
    return dict(config=config, runs=runs, metrics=metrics)


def score(forecast, comparison, diagnostic):
    """Keep the frozen schedule separate from the serial-only recalibration."""
    metrics, rows = {}, {}
    check([case["case"] for case in comparison["cases"]] ==
          ["serial0", "overlap1", "overlap2", "serial3"], "unexpected physical order")
    for name in ("serial", "overlap", "diagnostic"):
        group = [c for c in comparison["cases"] if c["arm"] == ("serial" if name == "serial" else "overlap")]
        run = diagnostic if name == "diagnostic" else forecast["runs"][name+"_450"]
        prediction = run["summary"]
        for key, field in (("wall", "wall_count"), ("head", "dense_count"),
                           ("guest", "guest_count"), ("hits", "hits"),
                           ("polls", "poll_total"), ("post", "post_count")):
            metrics[name+"_"+key+"_residual"] = mean(c[field] for c in group)-prediction[key]
        estimates = []
        for i, raw in enumerate(run["raw_ends"]):
            observation = [mean(c["trace"]["jobs"][i]["endpoint_count"][k] for c in group)
                           for k in range(2)]
            estimates.append(dict(job=i, predicted=raw, observed=observation,
                                  residual=[x-raw for x in observation]))
        rows[name] = estimates
        metrics[name+"_raw_end_low"], metrics[name+"_raw_end_high"] = estimates[-1]["residual"]
        metrics[name+"_max_abs_raw_mid"] = max(abs(mean(x["residual"])) for x in estimates)
    metrics["saving_residual"] = metrics["serial_wall_residual"]-metrics["overlap_wall_residual"]
    metrics["raw_shift"] = -forecast["metrics"]["serial_less_overlap_450_raw"]
    return dict(metrics=metrics, estimates=rows, diagnostic=diagnostic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--serial-control", type=Path,
                        help="replace both priors with serial controls from the mixed binary")
    parser.add_argument("--score", type=Path,
                        help="frozen forecast JSON, used with --serial-control and its diagnostic log")
    args = parser.parse_args()
    if args.score and (not args.serial_control or args.prepare):
        parser.error("scoring requires a diagnostic from --serial-control")
    config = (serial_calibration(json.loads(args.serial_control.read_text())) if args.serial_control else
              calibrate(json.loads(args.chain.read_text()), json.loads(args.head.read_text())))
    if args.prepare:
        prepare(args.build, config, "controls.txt" if args.serial_control else "mixed.txt")
    elif args.score:
        lines = (sys.stdin.read() if str(args.build) == "-" else
                 (args.build/"control_diagnostic.log").read_text()).splitlines()
        forecast = json.loads(args.score.read_text())
        check(forecast["config"] == calibrate(json.loads(args.chain.read_text()),
                                               json.loads(args.head.read_text())), "forecast input changed")
        print(json.dumps(score(forecast, json.loads(args.serial_control.read_text()),
                               decode(lines, config, 450, True)), indent=2))
    else:
        print(json.dumps(analyze(args.build, config), indent=2))


if __name__ == "__main__":
    main()
