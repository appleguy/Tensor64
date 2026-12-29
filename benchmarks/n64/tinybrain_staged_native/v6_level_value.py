"""Replay memory value for a guarded mixed-V6 b18 placement."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json

import shape_cases
import whole_v6
from codesign.tick_e2e import whole_policy
from codesign.tick_e2e.joint_residency import Grant
from codesign.tick_e2e.whole_selection import bind
from joint_placement_reader import compile_placement

ROM = "b6a12cfefcd7b06858c03dd99a0aae0cad51dec58c21c13f0fe6123df262fe25"


def read(path):
    return json.loads(Path(path).read_text())


def bound(placement):
    return {k: placement[k] for k in ("address_space", "publication", "windows", "exclusions")}


def placement_rows(doc):
    return [(slot["payload"][0], slot["payload"][1] - slot["payload"][0],
             slot["guard_before"], slot["guard_after"]) for slot in doc["slots"]]


def verify_observed(policy, desc, capture):
    result = capture["result"]
    physical = result["placement"]
    rows = [(slot["base"], slot["bytes"], slot["lo"], slot["hi"]) for slot in physical["slots"]]
    rule = bind(policy, desc["experts"])
    phases = result["phases"][2:]
    path = [(p["input"], p["output"]) for p in phases]
    if (path != [(31928, 21661), (21661, 25), (25, 7)]
            or not capture["readback_verified"] or capture["rom_zhash"] != ROM or result["rom_zhash"] != ROM or not result["physical"]
            or result["ids"]["steps"] != 3 or not result["ids"]["stop"]
            or rule != policy["placement_rule"] or rule["quotas"] != physical["quotas"]
            or rule["tie"] != "lower_id" or rows != placement_rows(policy["placement"])):
        raise ValueError("capture is outside the b18 placement control")
    return result


def cases(grant):
    windows = grant["windows"]
    largest, second = sorted(range(len(windows)), key=lambda i: windows[i][1] - windows[i][0],
                             reverse=True)[:2]
    lo, hi = windows[largest]
    cut = (hi - lo) // 2
    # Same bytes removed from one or two actual windows; retain all exclusions.
    spread = [[a, b - cut if i in (largest, second) else b]
              for i, (a, b) in enumerate(windows)]
    yield "no-retention", [], None
    yield "largest-window-only", [windows[largest]], None
    yield "largest-window-withheld", [w for i, w in enumerate(windows) if i != largest], None
    yield "same-byte-trim-two-windows", spread, None
    yield "full-q4-only", windows, "Q4"
    yield "full-half-only", windows, "HALF"
    yield "full-both-repacked", windows, None


def solve_cases(policy, desc, model):
    incumbent = policy["placement"]
    grant = bound(incumbent)
    yield "linked-control", incumbent, "linked", "Q4+HALF"
    groups = {x["layer"]: x["group"] for x in model["expert_layers"]}
    steps = whole_v6.sequence(desc)
    for label, windows, shape in cases(grant):
        narrowed = dict(grant, windows=windows)
        eligible = [replace(step, rank_weights=())
                    if isinstance(step, whole_policy.Branch) and shape and groups[step.layer] != shape
                    else step for step in steps]
        # Keep the deployed prior, one route-discovery policy and all group prices.
        # No capture, prefill fanout or decode route is needed to select quotas.
        plan, audit, _ = whole_policy.score(eligible, policy["groups"], narrowed, model, None,
                                             policy["repeats"], policy["scale"],
                                             policy["contention"], False)
        yield label, plan, audit["status"], shape or "Q4+HALF"


def usable_bytes(grant):
    spans = tuple(map(tuple, grant["exclusions"]))
    # Exclusions may be nested in each other in the actual grant. Merge before
    # giving the shared Grant the interval union.
    union = []
    for lo, hi in sorted(spans):
        if union and lo <= union[-1][1]:
            union[-1] = (union[-1][0], max(hi, union[-1][1]))
        else:
            union.append((lo, hi))
    checked = Grant(tuple(map(tuple, grant["windows"])), tuple(union))
    return sum(hi - lo for lo, hi in checked.gaps())


def measure(policy, desc, model, capture):
    result = verify_observed(policy, desc, capture)
    grant = bound(policy["placement"])
    rows = []
    for name, plan, status, shapes in solve_cases(policy, desc, model):
        compile_placement(plan, model, grant)
        targets = dict(policy, placement=plan)
        traffic, end = whole_v6.checked_live(targets, result, desc, model, bound(plan))
        shape_counts = Counter(slot["group"] for slot in plan["slots"])
        rows.append(dict(case=name, selection_status=status, eligible=shapes,
                         slot_counts=dict(shape_counts), windows=plan["windows"],
                         available_bytes=usable_bytes(bound(plan)),
                         guarded_bytes=sum(s["allocation"][1] - s["allocation"][0] for s in plan["slots"]),
                         quotas=[len(x["slots"]) for x in plan["layers"]],
                         decode=traffic, closed_wave_decode_ticks=end - policy["prefix_ticks"]))
    control = rows[0]
    observed = [dict(pi=p["pi_bytes"], sd=p["sd_bytes"],
                     hits=sum(mask.bit_count() for mask in p["resident_expert"]["hit"]))
                for p in result["phases"][2:]]
    if control["decode"] != observed:
        raise ValueError("linked control disagrees with physical decode traffic")
    baseline_ticks = control["closed_wave_decode_ticks"]
    baseline_sd = sum(p["sd"] for p in control["decode"])
    for row in rows:
        row["decode_sd_delta_bytes"] = sum(p["sd"] for p in row["decode"]) - baseline_sd
        row["closed_wave_decode_delta_ticks"] = row["closed_wave_decode_ticks"] - baseline_ticks
    return dict(rom=ROM, rows=rows, observed=dict(
        control_decode_ticks=sum(p["ticks"] for p in result["phases"][2:]), decode=observed))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    inputs = read(args.bundle)["inputs"]
    desc = read(args.bundle.parent / inputs["model-description"])
    policy = read(args.bundle.parent / inputs["placement"])
    model = shape_cases.v6_model(desc, dict(alignment=2048, guard_before=4, guard_after=4))
    print(json.dumps(measure(policy, desc, model, read(args.capture)), indent=2))


if __name__ == "__main__":
    main()
