"""Hold out a beam-placement run against a saved window_pi transport fit."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .vi_score import arm
from .window_pi import FIELD, HALF, MIB, duration, predicted_pieces, transfer


def score_case(case, price):
    meta = arm(case)
    if meta["config"]["v_sync"] != FIELD or len(case["pi"]) != 43:
        raise ValueError("need the NTSC 43-piece transport calendar")
    origin = meta["origin"] // MIB * MIB
    regions = {"origin": (origin, origin+MIB), "fixed": (MIB, 2*MIB),
               "threshold": None, "none": (0, 0)}
    entry = case["watch"]["vi_in"]
    rows = [dict(id=p["id"], band=p["band"], address=p["dram"], size=p["bytes"],
                 observed=duration(p), join=p["join_hi"], predictions={}) for p in case["pi"]]
    for name, region in regions.items():
        calendar = predicted_pieces(case, price, "placed", region=region)
        for row, (start, end), p in zip(rows, calendar, case["pi"], strict=True):
            # Diagnostic only. Conditioning on the real LEN strips accumulated
            # launch and observation overhead from the transport residual.
            at = p["len_lo"]+case["post_count"]
            conditional = transfer(price, entry, at, p["dram"], p["bytes"],
                                   "placed", region=region)
            row["predictions"][name] = dict(len=start, join=end, elapsed=end-start,
                                             at_len=conditional)
    return dict(case=case["case"], origin=meta["origin"], entry=entry,
                vertical=meta["vertical"], rows=rows)


def score(data, price):
    if data["mode"] != "image_c" or not (data["timing_usable"] and data["trace_usable"]):
        raise ValueError("need accepted Image C timing")
    cases = [score_case(case, price) for case in data["cases"]]
    rows = [p for c in cases for p in c["rows"]]
    metrics = dict(cases=len(cases), pieces=len(rows))
    groups = {"all": rows, "after_quartet": [p for p in rows if p["band"] >= 4],
              "tail": [p for p in rows if p["band"] >= 30],
              "first": [c["rows"][28] for c in cases], "second": [c["rows"][-1] for c in cases]}
    for group, subset in groups.items():
        for name in rows[0]["predictions"]:
            for field in (("join",) if group in ("first", "second") else ("elapsed", "at_len", "join")):
                key = "join" if field == "join" else "observed"
                errors = [r[key]-r["predictions"][name][field] for r in subset]
                prefix = f"{name}_{group}_{field}"
                metrics[prefix+"_mae"] = mean(map(abs, errors))
                metrics[prefix+"_bias"] = mean(errors)
    return dict(metrics=metrics, cases=cases,
                fit={k:price[k] for k in ("slope", "extra", "intercept", "phase",
                                           "launch", "gap", "first", "second")},
                half_line_count=HALF)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("forecast", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.comparison.read_text()),
                           json.loads(args.forecast.read_text())["fit"])))


if __name__ == "__main__":
    main()
