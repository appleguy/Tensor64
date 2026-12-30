"""Partition one witnessed READY-to-use chain from a physical TBDS event tape."""
import argparse
import json
from pathlib import Path
import re
from runpy import run_path

try:
    from tinybrain_whole_v6_events_log import iter_events, KINDS
    from tinybrain_plan_observation_log import validate as validate_base
except ModuleNotFoundError:
    parent = Path(__file__).parent
    events = run_path(str(parent / "whole_v6_events_receipt.py"))
    iter_events, KINDS = events["iter_events"], events["KINDS"]
    validate_base = run_path(str(parent / "plan_observation.py"))["validate"]


def score(raw, job):
    meta = re.findall(r"^TBDS,EVMETA,i=(\d+),hz=(\d+),rows=(\d+),drop=0,wrap=\d+,.*$",
                      raw, re.MULTILINE)
    (phase, hz, rows), = (tuple(map(int, row)) for row in meta)
    events = list(iter_events(raw))
    if rows != len(events):
        raise ValueError("wire row count does not match metadata")

    packet = [e for e in events if e["job"] == job]

    def one(kind):
        row, = [e for e in packet if e["kind"] == kind]
        return row

    post, head, demand, ready, issue, idle, restore, use = (
        one(kind) for kind in (3, 5, 2, 24, 6, 8, 9, 10)
    )
    release, = [e for e in packet if e["kind"] == 14 and e["arg"] == 6]
    start = ready["tick"]
    returned = start + ready["value"]
    poll, = [e for e in packet if e["kind"] == 15 and
             start <= e["tick"] <= e["tick"] + e["value"] <= returned]
    if not (post["tick"] <= head["tick"] <= returned <= issue["tick"] <=
            idle["tick"] <= restore["tick"] <= use["tick"] <= release["tick"]):
        raise ValueError("invalid producer/use chronology")
    if not post["tick"] <= demand["tick"] <= use["tick"]:
        raise ValueError("consumer demand outside posted lifetime")
    not_pending = head["tick"]
    last_pending = max((e["tick"] for e in packet if e["kind"] == 4 and
                        post["tick"] <= e["tick"] <= not_pending), default=None)

    # Report concurrent spans as evidence of their position, with no movable-time credit.
    after_return = []
    for e in events:
        if e["kind"] not in (7, 15, 18, 19, 20, 21, 22, 24):
            continue
        a = max(returned, e["tick"])
        b = min(use["tick"], e["tick"] + e["value"])
        if a < b:
            after_return.append(dict(job=e["job"], kind=KINDS[e["kind"]],
                                     arg=e["arg"], start=a, end=b))
    ops = [(e["tick"], e["arg"]) for e in events if e["kind"] == 1]
    activation = [(a, b) for (a, op), (b, _) in zip(ops, ops[1:]) if
                  op == 6 and post["tick"] <= a <= b <= use["tick"]]
    boundaries = {KINDS[e["kind"]]: e["tick"] for e in packet
                  if e["kind"] in (25, 26, 27)}
    target = demand["value"] & 65535
    return {
        "phase": phase, "clock_hz": hz, "job": job,
        "layer": demand["value"] >> 24, "expert": (demand["value"] >> 16) & 255,
        "target_ordinal": target, "wanted_ordinal": ready["arg"],
        "future_target": target != ready["arg"],
        "counts": {
            "post": post["tick"], "last_pending": last_pending, "first_observed_head": not_pending,
            "ready_entry": start, "ready_return": returned, "demand": demand["tick"],
            "pi_issue": issue["tick"], "first_observed_pi_idle": idle["tick"],
            "pi_restore": restore["tick"], "first_use": use["tick"], "release": release["tick"],
            **boundaries,
        },
        "intervals_ticks": {
            "ready_elapsed": ready["value"],
            "head_poll": poll["value"],
            "busy_head_poll": poll["value"] if poll["arg"] else 0,
            "other_ready_call": ready["value"] - poll["value"],
            "ready_return_to_use": use["tick"] - returned,
            "first_observed_head_to_use": use["tick"] - not_pending,
            "demand_to_use": use["tick"] - demand["tick"],
        },
        "activation_operator_counts": activation,
        "observed_spans_between_return_and_use": after_return,
        "safe_movable_work_ticks": None,
        "device_sd_service_ticks": None,
    }


def validate(raw, *, physical, fixture, rom_zhash):
    """Runner adapter for the separate phase-1 observer fixtures."""
    if not isinstance(raw, str):
        raw = "\n".join(raw)
    lines = raw.splitlines()
    plain = [line for line in lines if not line.startswith(("TBDS,EV,", "TBDS,EVMETA,", "TBDS,EVWINDOW,"))]
    result = validate_base(plain, physical=physical, fixture=fixture, rom_zhash=rom_zhash)
    match, = re.findall(r"^TBDS,EVWINDOW,i=1,tile_first=0,tile_rows=(16|32),layer=0,"
                        r"expert=18,fanout=2,credits=(\d+),complete=1$", raw, re.MULTILINE)
    tile_rows, credits = map(int, match)
    if fixture != f"tinybrain-prompt33-ready{tile_rows}" or credits != 4:
        raise ValueError("wrong observer fixture, tile window, or linked credit setting")
    events = list(iter_events(raw))
    group, = [e for e in events if e["kind"] == 23 and e["arg"] == 0 and e["value"] == 18 << 16]
    coverage = {kind: {e["job"] for e in events if e["kind"] == kind and
                       (kind != 14 or e["arg"] == 6)}
                for kind in (2, 3, 5, 6, 8, 9, 10, 14, 24)}
    jobs = set(range(group["job"], group["job"] + 28))
    if any(observed != jobs for observed in coverage.values()):
        raise ValueError("incomplete same-group transfer chain")
    ordinary = score(raw, group["job"] + 24)
    down = score(raw, group["job"] + 16)
    if (ordinary["target_ordinal"], ordinary["wanted_ordinal"]) != (24, 23):
        raise ValueError("ordinary future-target witness changed")
    counts = down["counts"]
    if (down["target_ordinal"], down["wanted_ordinal"]) != (16, 16):
        raise ValueError("first down READY is not the wanted target")
    boundaries = ("prefix_project_return", "joined_release", "suffix_status_start")
    if not down["activation_operator_counts"] or any(key not in counts for key in boundaries):
        raise ValueError("missing G/U, activation, down boundaries")
    activation_start, activation_end = down["activation_operator_counts"][-1]
    if not (counts["prefix_project_return"] <= counts["joined_release"] <=
            activation_start <= activation_end <= counts["ready_entry"] <=
            counts["suffix_status_start"] <= counts["ready_return"]):
        raise ValueError("incomplete or misordered G/U, activation, down chain")
    result["ready_window"] = {"tile_first": 0, "tile_rows": tile_rows, "credits": credits,
                              "fanout": 2, "ordinary": ordinary, "down": down}
    return result


def main():
    from q8_capture_log import unpad

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("usb_log", type=Path)
    parser.add_argument("job", type=int, nargs="+")
    args = parser.parse_args()
    raw = unpad(args.usb_log.read_bytes()).decode()
    print(json.dumps([score(raw, job) for job in args.job], indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-profiler · Codex GPT-6 · 01a2c64b-e054-7cf0-b0d1-e5e052904cbd
