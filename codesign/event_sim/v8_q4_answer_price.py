"""Score a stock versus whole-band b18 pair from saved capture receipts."""

import json
import sys

from .v6_answer_price import _delta
from .v6_stream_price import HZ, score

FORECAST = {"geometry_matched_s": 8.721, "shape_projected_s": 65.687}


def compare(stock, whole, idle):
    return _compare(stock, whole, idle, targets=("tinybrain-answer", "tinybrain-answer-q4"),
                    forecast=FORECAST)


def compare_overlap(whole, overlap, idle):
    pair = _compare(whole, overlap, idle, targets=("tinybrain-answer-q4", "tinybrain-answer-overlap"),
                    forecast={})
    transport = overlap["result"]["overlap"]
    pair["control"] = pair.pop("stock")
    pair["candidate"] = pair.pop("whole_band")
    pair["transport"] = transport
    metrics = pair["metrics"]
    for name, group in transport["edges"].items():
        metrics.update({f"edge_{name}_{key}": value for key, value in group.items()})
    for key, value in transport["waits"].items():
        if key in ("work", "tail", "drain"):
            metrics[f"progress_{key}_s"] = value/HZ
        else:
            metrics[key] = value
    metrics.update({f"candidate_{key}": value for key, value in transport["traffic"].items()})
    pair["scope"] = ("Whole-band control minus overlap candidate. Read clocks are foreground callback "
                     "brackets, with different transport coverage across arms. Progress, tail and "
                     "drain are nested in wall. No DAT, PI occupancy or hidden-service estimate.")
    return pair


def compare_serial(whole, serial, serial_idle, overlap, overlap_idle):
    """Use two verified pairs to close the three-arm wall and traffic ledger."""
    staged = _compare(whole, serial, serial_idle,
                      targets=("tinybrain-answer-q4", "tinybrain-answer-serial"), forecast={})
    scheduled = compare_overlap(whole, overlap, overlap_idle)
    serial_transport = serial["result"]["overlap"]
    for field in ("layout", "config", "traffic", "edges"):
        if serial_transport[field] != scheduled["transport"][field]:
            raise ValueError(f"serial and overlapped staging differ in {field}")
    if serial_transport["idle"]["boot"] != scheduled["transport"]["idle"]["boot"]:
        raise ValueError("serial and overlapped PI profiles differ")
    if any(not pair["metrics"]["same_callback_totals"] for pair in (staged, scheduled)):
        raise ValueError("logical callback traffic differs across arms")
    effects = ("total_saved_s", "all_read_saved_s", "outside_read_saved_s", "prefill_wall_saved_s",
               "decode_wall_saved_s", "prefill_read_saved_s", "decode_read_saved_s")
    metrics = {}
    for name in effects:
        whole_to_serial = staged["metrics"][name]
        whole_to_overlap = scheduled["metrics"][name]
        metrics[f"staging_{name}"] = whole_to_serial
        metrics[f"scheduling_{name}"] = whole_to_overlap - whole_to_serial
        metrics[f"combined_{name}"] = whole_to_overlap
    return dict(serial_transport=serial_transport, whole_to_serial=staged, whole_to_overlap=scheduled,
                metrics=metrics,
                scope="Differences include associated code layout and control changes. Foreground "
                      "callback brackets move with scheduling. DAT/PI occupancy is unmeasured.")


def _compare(stock, whole, idle, *, targets, forecast):
    if (stock["target"], whole["target"]) != targets:
        raise ValueError("unexpected answer fixture pair")
    if (whole["action"] != "capture" or whole["terminal"] != whole["result"]["terminal"]
            or idle["target"] != "idle" or idle["action"] != "restore"
            or idle["status"] != "complete" or idle["evidence"] != "physical-capture"
            or idle["terminal"] != "SAVE_DMA_COMPLETE,DONE" or not idle["result"]["idle"]
            or not idle["readback_verified"] or idle["sram_before"] != whole["sram_after"]
            or idle["sram_after"] != idle["sram_before"]):
        raise ValueError("expected verified candidate capture followed by verified idle")

    a, b = score(stock), score(whole)
    if (a["prompt"] != b["prompt"] or a["ids"] != b["ids"]
            or not all(run["completed_sd_answer"] and run["reference"]["ids_equal"]
                       and run["reference"]["bytes_equal"] for run in (a, b))
            or [r["output_hex"] for r in a["choices"]] != [r["output_hex"] for r in b["choices"]]):
        raise ValueError("both arms must match the archived path through natural stop")

    phases = {key: _delta(row, b["phases"][key]) for key, row in a["phases"].items()}
    decisions = [{key: _delta(x[key], y[key]) for key in ("decision", "piece")}
                 for x, y in zip(a["choices"], b["choices"], strict=True)]
    wall = a["total_ticks"] - b["total_ticks"]
    reads = sum(p["read_ticks"] for p in phases.values())
    def traffic_matches(row):
        return row["calls"] == row["sectors"] == 0

    metrics = dict(
        matching_ids=len(a["ids"]),
        total_saved_s=wall/HZ,
        inference_saved_s=(a["infer_ticks"]-b["infer_ticks"])/HZ,
        all_read_saved_s=reads/HZ,
        outside_read_saved_s=(wall-reads)/HZ,
        same_callback_totals=int(all(map(traffic_matches, phases.values()))
                                 and all(traffic_matches(row) for d in decisions for row in d.values())),
        **forecast,
    )
    for name, row in phases.items():
        for key in ("ticks", "read_ticks", "other_ticks"):
            metrics[f"{name}_{key.removesuffix('_ticks')}_saved_s" if key != "ticks"
                    else f"{name}_wall_saved_s"] = row[key]/HZ
        for key in ("calls", "bytes"):
            metrics[f"{name}_{key}_delta"] = row[key]
    for index, row in enumerate(decisions):
        for kind, delta in row.items():
            for key, label in (("ticks", "wall"), ("read_ticks", "read"), ("other_ticks", "other")):
                metrics[f"id{index}_{kind}_{label}_saved_s"] = delta[key]/HZ
    for name, predicted in forecast.items():
        metrics[f"prefill_outside_read_minus_{name}"] = phases["prefill"]["other_ticks"]/HZ-predicted
    return dict(stock=a, whole_band=b, idle=idle["terminal"], hz=HZ, phase_deltas=phases,
                decision_deltas=decisions, metrics=metrics,
                scope="Stock minus whole-band, matched b18 through EOS. Read callback time is nested "
                      "in wall and includes SD, PI, and host activity. Equal totals do not identify "
                      "individual extents. Outside-read time includes cache and other CPU/SDK work.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--overlap", action="store_true", help="compare the TBAQ control to TBAO r3")
    modes.add_argument("--serial", action="store_true",
                       help="compare TBAQ, TBAZ, TBAZ idle, TBAO r3 and TBAO idle")
    args = parser.parse_args()
    scorer = compare_serial if args.serial else compare_overlap if args.overlap else compare
    print(json.dumps(scorer(*json.load(sys.stdin)), indent=2, allow_nan=False))
