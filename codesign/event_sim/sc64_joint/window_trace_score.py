"""Score the twelve independent Q4 PI readbacks and size a joined capture.

The continuous estimate inserts only scheduled quiet intervals. Neither
an inter-layer card operation nor a second marker stream is assumed.
"""
import json

from .activation_score import check_trace
from .ledger import check, stem, ticks
from .ledger_score import ERRORS, load
from .prep import native_cases
from .run import read_log
from .state_trace import activity, trace
from .window_trace import arguments, ARMS, job, TAG

PAD = 8176  # n64_profiler, &ticks[12:4]
PERIOD = 32  # core clocks between ticks in mode 0x0b


def quiet(count):
    check(count >= 0 and count == int(count), "overlapping or fractional guest interval")
    # At equality the next marker can take priority over the time pad.
    # Unknown phase matters for gaps within one slow tick of a threshold.
    cycles = ticks(int(count))
    lo = max(0, (cycles//PERIOD-1)//PAD)
    hi = ((cycles+PERIOD-1)//PERIOD)//PAD
    return dict(count=int(count), low=lo, pads=cycles//(PAD*PERIOD), high=hi)


def concatenate(rows, last):
    """Hold the measured windows fixed. Replace re-arms by gap time."""
    gaps = []
    total = dict(active=1, elapsed=0, low=0, pads=0, high=0)
    previous = None
    for row in rows:
        if previous is not None:
            delta = quiet(row["open"]-previous)
            gaps.append(delta)
            for key in ("low", "pads", "high"):
                total[key] += delta[key]
        total["active"] += row["events"]-1
        total["elapsed"] += row["slow_ticks"]
        previous = row["close"]
        row["cumulative"] = total["active"]+total["pads"]
    before, after = quiet(rows[0]["open"]), quiet(last-previous)
    for key in ("low", "pads", "high"):
        total["window_"+key] = total["active"]+total[key]
        total["step_"+key] = total["window_"+key]+before[key]+after[key]+1
    # A time-only entry must consume at least PAD slow ticks. This bound
    # allows a different timestamp phase inside each measured interval.
    states = sum(row["states"] for row in rows)
    edges = states + 1 + 2*len(rows)
    window_cycles = (total["elapsed"]+len(rows))*PERIOD + sum(ticks(g["count"]) for g in gaps)
    full_cycles = window_cycles+ticks(before["count"])+ticks(after["count"])
    total["window_bound"] = edges + (window_cycles+PERIOD-1)//(PAD*PERIOD)
    total["step_bound"] = edges+1 + (full_cycles+PERIOD-1)//(PAD*PERIOD)
    for cap in (2048, 2560):
        total[f"first_full_{cap}"] = next((i for i,x in enumerate(rows)
                                           if x["cumulative"] >= cap), -1)
        total[f"remaining_{cap}"] = cap-total["step_pads"]
    return dict(before=before, between=gaps, after=after, totals=total)


def read(build, layer, mode):
    args = job(build, layer, mode)
    name = stem(*args[1:])
    data = load(*args)
    words = trace(read_log(build/(name+".log"), "LEDGER_OK"), mode)
    return data, words


def score(root, builds):
    source = root/"early/folded/slots/prep/carry/activation/isolated"
    plan = json.loads((source/f"trace-a12-{TAG}.json").read_text())
    results, rows = {}, []
    for _,i,layer,native,origin,*_ in native_cases(root, (TAG,)):
        check_trace(native, layer, origin, plan, TAG)
        control = words = None
        for profile, mode in ARMS:
            data, events = read(builds[profile], layer, mode)
            if control is None:
                control = data
            check(control == data, f"bus changed on {profile} {mode} layer {i}")
            if mode:
                if words is None:
                    words = events
                check(events == words, f"readback changed on {profile} layer {i}")
        end = control["end"]
        row = activity(words)
        states = [w["value"] for w in words if w["kind"]==5]
        row["combined_falls"] = sum(a==3 and b==0 for a,b in zip(states,states[1:]))
        check(row["dat"] == row["dma"] == end["jobs"] and not end["joins"]
              and end["stops"] == end["jobs"] and end["end"] == end["joined"]
              and all(x["ticks"]>=PAD for x in words if x["kind"] == 0)
              and [x["value"] for x in words if x["kind"] == 5][-1]==0
              and words[1]["value"]==0x6201 and words[-1]["value"]==0x6202,
              "incomplete SD or marker interval")
        opening, = [a for a,b,units,label in plan["spans"] if label==f"L{i} list publication"]
        close = plan["layers"][i]["expert"]+native["pi"][-1]["joined"]
        check(opening == int(opening) and close == int(close), "fractional marker")
        row.update(layer=i, open=int(opening), close=int(close),
                   slow_ticks=sum(x["ticks"] for x in words[2:]),
                   zero_state=sum(x["kind"] == 5 and not x["ticks"] for x in words))
        row.update({k:end[k] for k in ("jobs","requests","sd_bytes","words","joined","visits",*ERRORS)})
        rows.append(row)
        results[i] = dict(bus=control, trace=words)
    check(len(rows)==12 and all(any(r["open"]<=a<=b<=r["close"] for r in rows)
                           for a,b,units,label in plan["spans"] if set(units)&{"sd","sd_window"}),
          "unaccounted SD interval")
    model = concatenate(rows, plan["ticks"])
    metrics = dict(layers=len(rows), cases=len(ARMS)*len(rows), matched_trace_pairs=2*len(rows),
                   matched_bus_pairs=3*len(rows), peak=max(r["events"] for r in rows))
    for key in ("events","states","markers","time_only","zero_state","combined_falls","dat","dma","clock_stop",
                "jobs","requests","sd_bytes","words","visits",*ERRORS):
        metrics[key] = sum(x[key] for x in rows)
    metrics.update({"model_"+k:v for k,v in model["totals"].items()})
    return results, dict(layers=rows, model=model, metrics=metrics)


def cli():
    args, builds = arguments(__doc__, reduce=True)
    records, summary = score(args.root.resolve(), builds)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("events",records),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(obj,f,separators=(",",":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
