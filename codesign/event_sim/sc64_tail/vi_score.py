"""Price the crossed PI destination / display phase experiment from physical samples.

Normalize the DATA length write to the completion observation. Also report
the coarser post-to-last-join time, which includes instrumentation, start and
launch delays. VI_CURRENT samples bracket each measured piece. No estimate
of a framebuffer location is inferred from the binary.
"""
import argparse
import json
from pathlib import Path
from statistics import mean


TICKS_MS = 46875
CONFIG = ("control", "origin", "width", "h_start", "v_start", "v_sync", "x_scale", "y_scale")


def phase(v, start, stop, sync):
    """Classify the entire enclosing beam interval, including a vertical wrap."""
    a, b = (v[k] & 0x3fe for k in ("start_current", "end_current"))
    if not 0 < start < stop < sync or max(a, b) >= sync:
        raise ValueError("invalid beam range")
    if a <= b:
        if start <= a and b < stop:
            return "active"
        if stop <= a or b < start:
            return "blank"
    elif a >= stop and b < start:
        return "blank"
    return "edge"


def arm(row):
    vi = row["vi"]
    cfg = {k:vi["arm"][k] for k in CONFIG}
    if cfg != {k:vi["done"][k] for k in CONFIG} or not (cfg["control"] & 3):
        raise ValueError("display changed or disabled")
    pieces = [p for p in row["pi"] if p["band"] < 4]
    if len(pieces) != 5 or sum(x["bytes"] for x in pieces) != 4*52224:
        raise ValueError("incomplete quartet")
    start, stop = (cfg["v_start"] >> 16) & 1023, cfg["v_start"] & 1023
    beam = [phase(p["vi"], start, stop, cfg["v_sync"]) for p in pieces]
    target = vi["target"]
    wanted = "active" if target == 196 else "blank"
    if target not in (196, 430) or set(beam) != {wanted}:
        raise ValueError(f"sampled phase outside comparison {beam}")
    intervals = [p["join_hi"]-p["len_lo"] for p in pieces]
    done = pieces[-1]["join_hi"]
    if min(intervals) <= 0 or sum(intervals) > done:
        raise ValueError("inconsistent launch / join times")
    return dict(case=row["case"], dram=vi["dram"], target=target, address=pieces[0]["dram"],
                origin=cfg["origin"], config=cfg, vertical=[start,stop], phase=wanted,
                samples=[[p["vi"][k] & 0x3fe for k in ("start_current","end_current")] for p in pieces],
                lengths=[p["bytes"] for p in pieces], intervals=intervals,
                wire=sum(intervals), done=done, residual=done-sum(intervals),
                wall=row["wall_count"], observe=row["first_sample"], head=row["first_head"])


def interaction(cells):
    return ((cells["high_196"] - cells["low_196"]) -
            (cells["high_430"] - cells["low_430"]))


def score(data, forecast):
    if data["mode"] != "image_c" or not all(data[k] for k in ("timing_usable", "trace_usable")):
        raise ValueError("requires a usable Image C result")
    rows = [arm(c) for c in data["cases"]]
    keys = [f'{r["dram"]}_{r["target"]}' for r in rows]
    if len(keys) != 8 or set(keys) != set(forecast) or len(set(keys[:4])) != 4 or keys != keys[::-1]:
        raise ValueError("incomplete or non-mirrored crossover")
    if not all(r["config"] == rows[0]["config"] and r["lengths"] == rows[0]["lengths"]
               for r in rows):
        raise ValueError("dynamic configuration / unmatched PI cuts")
    addresses = {r["dram"]: r["address"] for r in rows}
    if addresses["high"] - addresses["low"] != 0x100000 or any(
            r["address"] != addresses[r["dram"]] for r in rows):
        raise ValueError("unmatched quartet addresses")
    out = {}
    for field in ("wire", "done", "residual", "wall", "observe"):
        forward = dict(zip(keys[:4], (r[field] for r in rows[:4])))
        reverse = dict(zip(keys[4:], (r[field] for r in rows[4:])))
        cells = {k:mean([forward[k], reverse[k]]) for k in forward}
        value = interaction(cells)
        out[field] = dict(cells=cells, active_high_low=cells["high_196"]-cells["low_196"],
                          blank_high_low=cells["high_430"]-cells["low_430"],
                          interaction=value, interaction_ms=value/TICKS_MS,
                          mirrored=[interaction(forward), interaction(reverse)])
    predicted = interaction(forecast)
    residuals = {k:v-forecast[k] for k,v in out["done"]["cells"].items()}
    return dict(rows=rows, contrast=out, forecast=forecast, predicted=predicted,
                residuals=residuals, interaction_error=out["done"]["interaction"]-predicted,
                first_complete=sum(r["head"] == 8 for r in rows))


def crossover(near, far, forecast):
    """Change only the displayed MiB, keeping PI destinations and phase fixed."""
    a = score(near, forecast)
    b = score(far, dict(forecast, high_196=forecast["low_196"]))
    for x, y in zip(a["rows"], b["rows"], strict=True):
        if (any(x[k] != y[k] for k in ("address", "lengths", "case", "target"))
                or dict(x["config"], origin=x["origin"]+0x100000) != y["config"]
                or x["address"] >> 20 != (x["origin"] >> 20) - int(x["dram"] == "low")):
            raise ValueError("display shift or matched PI calendar not observed")
    effect = {}
    for metric, contrast in a["contrast"].items():
        control = b["contrast"][metric]
        ticks = contrast["interaction"]-control["interaction"]
        effect[metric] = dict(count=ticks, ms=ticks/TICKS_MS,
                              mirrored=[x-y for x,y in zip(contrast["mirrored"], control["mirrored"])])
    return dict(near=a, far=b, effect=effect, prediction_error=effect["done"]["count"]-a["predicted"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--far", type=Path, help="matched eight cases with display origin one MiB higher")
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text())
    forecast = json.loads(args.forecast.read_text())["first_four"]
    result = crossover(data, json.loads(args.far.read_text()), forecast) if args.far else score(data, forecast)
    if args.metrics and args.far:
        scalars = {f"{k}_difference":v["count"] for k,v in result["effect"].items()}
        scalars["prediction_error"] = result["prediction_error"]
        for arm_name in ("near", "far"):
            row = result[arm_name]
            scalars[arm_name+"_first_complete"] = row["first_complete"]
            scalars[arm_name+"_predicted"] = row["predicted"]
            scalars.update({f"{arm_name}_{k}":v["interaction"] for k,v in row["contrast"].items()})
        args.metrics.write_text(json.dumps(scalars, indent=2)+"\n")
    elif args.metrics:
        scalars = {k:result[k] for k in ("first_complete","predicted","interaction_error")}
        for field, row in result["contrast"].items():
            scalars.update({f"{field}_{k}":v for k,v in row.items() if isinstance(v, (int,float))})
            scalars.update({f"{field}_{k}":v for k,v in row["cells"].items()})
        args.metrics.write_text(json.dumps(scalars, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
