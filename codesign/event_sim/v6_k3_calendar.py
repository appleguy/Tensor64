"""Compare ordered Stripe32 on the original and paired K3/V1 clocks.

Keep first readout pricing, prompt lengths and expert simulation fixed. Only
the three joined K/V windows are transferred. The suffix comparison is the
matched one. The old band's price difference is a calibration effect.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean
import json

from . import v6_k3_window as window
from .v6_early_score import contrast
from .v6_resource_score import MS, read
from .v6_value_layout import ALL, PHASE, adjust, clocks, group_costs, load_case

TRAFFIC = ("positions", "pieces", "pi_MB", "sd_MB", "demand_MB", "early_MB",
           "fill_jobs", "fill_MB", "fill_unused", "fill_misses", "fill_wraps")
WALL = ("early_wait_ms", "exposed_ms", "idle_ms", "expert_ms")


def propagation(old, new, local, windows):
    """Verify actual position-level wall and any lost opportunity at SD."""
    if len(old) != len(new) or not old:
        raise ValueError("unmatched positions")
    saved, wait, downstream = [], [], []
    for a, b in zip(old, new, strict=True):
        if a[:3] != b[:3] or a[7:] != b[7:]:
            raise ValueError("different position or expert schedule")
        saved.append(a[3] - b[3])
        wait.append(b[6] - a[6])
        downstream.append(saved[-1] + wait[-1])
    if sum(downstream) != windows * local:
        raise ValueError("paired wall is not explained by the K/V and SD clocks")
    return dict(positions=len(old), wins=sum(x>0 for x in saved), losses=sum(x<0 for x in saved),
                local_count=local, gross_ms=windows * local / len(old) / MS,
                recovered_ms=fmean(saved)/MS, wait_change_ms=fmean(wait)/MS,
                worst_position_count=min(saved), best_position_count=max(saved))


def head_margin(trace):
    """Count up to the read start, relative to last raw arrival. No extra credit."""
    rows = {}
    for layer in trace["layers"]:
        i = layer["layer"]
        prefix = f"L{i} "
        labels = [(a, label[len(prefix):]) for a, _, _, label in trace["spans"]
                  if label.startswith(prefix)]
        if not any(name == "K3 and V1 joint exit" for _, name in labels):
            continue
        observation = min(a for a, name in labels if name.startswith("early HEAD "))
        rows[i] = observation - layer["early_endpoints"][-1]
    return rows


def evaluate(root, controls, output):
    tree = root/"body/value/exact/decode/ordered"
    color = tree/"qk/stripe/physical/color"
    directories = dict(previous=tree/"blocked/calendar/stripe32",
                       control=color/"calendar/control", low=color/"calendar/low")
    observation = read(color/"physical/score.json")
    fees = group_costs(read(root/"attention/append/readout-idle/integrated/contention/score.json"))
    grades = read(controls)["models"]["v6-body"]["cases"]
    cases = {name:load_case(directory,"body","stripe32") for name,directory in directories.items()}
    native = {k:read(d/"body.json.gz")["policies"][ALL] for k,d in directories.items()}
    joint = {}
    for name in ("control", "low"):
        match = native[name]["resident1"]["decoded"]
        cal = dict(match["projection"], decode_value=match["decode_value"])
        expected = window.install(cal, observation, name)["decode_value"]["joint"]
        if expected != cases[name][0]["decode_value"]["joint"]:
            raise ValueError("wrong measured window")
        joint[name] = expected
    local = joint["control"]["total"]-joint["low"]["total"]
    grade = cases["low"][1]["grade"]
    results, metrics = {}, dict(local_count=local,local_ms=local/MS)
    margins = head_margin(read(directories["low"]/"signed/trace-body-strips.json"))
    for i, count in margins.items():
        metrics[f"b01_L{i}_raw_lead_count"] = count
    for donor in ("resident1","resident6"):
        arm = f"retain38/{donor}/signed-d"
        ref = native["previous"][donor]
        draws, traffic, decoded, summaries, contrasts = {}, {}, {}, {}, {}
        for name, (data, signed) in cases.items():
            replay = native[name][donor]
            if (signed["grade"] != grade or replay["total"] != ref["total"] or
                    replay["decoded"]["lengths"] != ref["decoded"]["lengths"]):
                raise ValueError("different expert work or saved tape")
            decoded[name] = replay["decoded"]["results"][arm]
            base = data["results"][donor][ALL]
            fills = base["first_fills"]
            sums = base["summary"]
            traffic[name] = {k:sums[k] for k in TRAFFIC+WALL}
            prev = cases["previous"][0]["results"][donor][ALL]
            if (any(sums[k]!=prev["summary"][k] for k in TRAFFIC)
                    or fills != prev["first_fills"]):
                raise ValueError("changed demand, PI or first fills")
            rows = signed["donors"][donor]["arms"]
            turns = rows["strips"]["turns"]
            draws[name] = [adjust(t, fills[t["id"]], fees[0]) for t in turns]
            if name == "low":
                draws["fixed"] = rows["fixed"]["turns"]
                draws["phase"] = rows[PHASE]["turns"]
                draws["max_fill_fee"] = [adjust(t, fills[t["id"]], fees[1]) for t in turns]
        low, control = decoded["low"], decoded["control"]
        before = decoded["previous"]
        n = len(low["rows"])
        windows = round(low["means"]["joint_kv"] * n)
        if (windows != len(margins)*n or low["means"]["joint_kv"] != control["means"]["joint_kv"]
                or any(low["means"][key]!=a["means"][key] for a in (control,before)
                       for key in ("body_bytes","body_requests"))):
            raise ValueError("different placements or transfer work")
        delta = propagation(control["rows"],low["rows"],local,windows)
        delta["windows"] = windows
        delta["per_position"] = windows/n
        delta["calibration_ms"] = fmean(a[3]-b[3] for a,b in zip(
            before["rows"],control["rows"],strict=True))/MS
        for name, rows in draws.items():
            summaries[name] = clocks(rows,grade)
            if name != "low":
                contrasts[name] = contrast(rows, draws["low"],grades)
                metrics.update({donor+"_vs_"+name+"_"+k:v for k,v in contrasts[name]["summary"].items()})
            metrics.update({donor+"_"+name+"_"+k:v for k,v in summaries[name].items()})
        if (any(t["prefill_ms"] != u["prefill_ms"] for t,u in
                zip(draws["control"], draws["low"], strict=True))
                or abs(contrasts["control"]["summary"]["mean_ms"]*64 -
                       n*delta["recovered_ms"]) > 1e-5):
            raise ValueError("overlapping or missing first prediction")
        terms = {name: rec["wall_ms"] for name,rec in decoded.items()}
        metrics.update({donor+"_"+k:v for k,v in delta.items()})
        metrics.update({donor+"_"+k:v for k,v in traffic["low"].items()})
        results[donor] = dict(propagation=delta,summary=summaries,traffic=traffic,
                              contrasts=contrasts,turns=draws["low"],prior_readout_wall_ms=terms)
    out = dict(evidence="SIM-CONDITIONAL",policy=ALL,grade=grade,results=results,metrics=metrics,
               raw_lead_b01=margins, joint=joint, prompt_group_count=fees[0],
               scope="V6KC at translated page phases. Ordered V. Assumes the 43 to 2 overlay releases ring 3. No device request measured.")
    output.write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("controls", type=Path)
    p.add_argument("out", type=Path)
    args=p.parse_args()
    evaluate(args.root,args.controls,args.out)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.204
