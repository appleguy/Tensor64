"""Compare exact V layouts and price first-decision SD windows once.

Read archived early_slates and signed_readout results. A paired full-list
cost replaces publication, polling and incremental contention. The lookup
and wrap, destination update and all later decode work stay on their
original clocks. The calibration only applies to complete first samples.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean
import json

from .v6_early_score import contrast
from .v6_packet_turn import totals
from .v6_projection import check_value_layout, panel
from .v6_resource_score import MS, read

ALL = "ringvalue611+row32.lookup__all"
PHASE = "ringvalue611+row32.lookup__phase"
CHARGES = ("publish", "poll", "work", "pi")


def group_costs(data):
    panel(data, "v6-head-sd")
    m = data["metrics"]
    if (data["hz"] != 1000 * MS or m["first_complete"] != 4
            or m["observed_jobs"] != 32 or m["sd_bytes"] != 4 * 8 * 111 * 512
            or not 0 < m["group_cost"] <= m["max_group_cost"]):
        raise ValueError("transfer requires four complete V6HD first observations")
    return m["group_cost"], m["max_group_cost"]


def adjust(turn, fill, fee):
    """Transfer a full eight-job charge even for the final partial group."""
    groups, terms = fill["groups"], fill["terms"]
    if (fill["mode"] != "all" or not groups or fill["misses"] or fill["drain"]
            or terms["idle"] or fill["polls"] != len(groups) or fee <= 0
            or len(fill["jobs"]) != fill["cursor"] - fill["start"]
            or any(job[1] != 111 for job in fill["jobs"])
            or turn["first_fill_bytes"] != len(fill["jobs"]) * 111 * 512
            or fill["count"] != sum(terms.values())
            or abs(turn["first_fill_ms"] * MS - fill["count"]) > 1e-5):
        raise ValueError("first-fill transfer requires a no-retry matched ledger")
    cursor = fill["start"]
    for i, g in enumerate(groups):
        jobs = min(8, fill["cursor"] - cursor)
        if (jobs < 1 or g["band"] != 16*i or g["first"] != cursor or g["jobs"] != jobs
                or g["full_head"] != cursor + jobs
                or not g["posted"] < g["end"] <= g["visible"] <= g["observed"]):
            raise ValueError("inconsistent first-fill publication")
        cursor += jobs
    if cursor != fill["cursor"]:
        raise ValueError("incomplete first-fill coverage")
    extra = (len(groups) * fee - sum(terms[k] for k in CHARGES)) / MS
    return dict(turn, first_fill_ms=turn["first_fill_ms"] + extra,
                prefill_ms=turn["prefill_ms"] + extra, turn_ms=turn["turn_ms"] + extra,
                replaced_ms=extra, groups=len(groups))


def clocks(turns, grade):
    scores = totals(turns, grade)
    if any(t["generated"] != 1+t["steps"] or
           abs(t["turn_ms"] - t["prefill_ms"] - t["decode_ms"]) > 1e-5 for t in turns):
        raise ValueError("initial output is part of prefill")
    result = dict(mean_s=scores["suite_s"]/64, suite_s=scores["suite_s"],
                  step_ms=scores["step_ms"], first_s=fmean(t["prefill_ms"] for t in turns)/1000,
                  fill_ms=fmean(t.get("first_fill_ms", 0) for t in turns),
                  replacement_ms=fmean(t.get("replaced_ms", 0) for t in turns))
    for judge, seconds in scores["seconds_per_complete"].items():
        result[judge+"_s_per_full"] = seconds
        for item in ("complete", "unsupported"):
            result[judge+"_"+item] = grade["judges"][judge][item]
    return result


def load_case(directory, reader, name):
    source = read(directory/"score.json")["arms"][reader]
    signed = read(directory/"signed"/"score.json")
    if signed["policy"] != ALL or signed["evidence"] != "SIM-CONDITIONAL":
        raise ValueError("expected the signed, filled readout policy")
    priced = signed["results"][reader]
    if name in ("native", "stripe32"):
        check_value_layout(source["prompt_value"], source["decode_value"])
        if source["decode_value"]["mode"] != name:
            raise ValueError("wrong matched V layout")
    if source["grade"] != priced["grade"]:
        raise ValueError("grades must remain read-only across schedules")
    return source, priced


def evaluate(root, controls, out):
    layout = root/"body/value/exact/decode/ordered/blocked/calendar"
    early = root/"attention/append/readout-idle/integrated"
    fees = group_costs(read(early/"contention/score.json"))
    models = read(controls)["models"]
    metrics, results = {}, {}
    for reader in ("body", "a12"):
        cases = {"previous": load_case(early, reader, "previous")}
        if reader == "body":
            cases.update({s:load_case(layout/s, reader, s) for s in ("native","stripe32")})
        selected = "stripe32" if reader == "body" else "previous"
        grades = models["v6-"+reader]["cases"]
        grade = cases[selected][1]["grade"]
        results[reader] = dict(grade=grade, selected=selected, donors={})
        for donor in ("resident1", "resident6"):
            runs, summaries, comparisons, traffic = {}, {}, {}, {}
            for name, (data, signed) in cases.items():
                if signed["grade"] != grade:
                    raise ValueError("inconsistent grade identity")
                base = data["results"][donor][ALL]
                raw = signed["donors"][donor]["arms"]
                if name == selected:
                    runs["fixed"] = raw["fixed"]["turns"]
                    runs["phase"] = raw[PHASE]["turns"]
                sums = base["summary"]
                traffic[name] = {k:sums[k] for k in ("positions","pieces","pi_MB","sd_MB",
                    "demand_MB","early_MB","early_wait_ms","exposed_ms","idle_ms","expert_ms",
                    "fill_jobs","fill_MB","fill_unused","fill_misses","fill_wraps")}
                fills = base["first_fills"]
                initial = raw["strips"]["turns"]
                runs[name+"_prior_fee"] = initial
                runs[name] = [adjust(t, fills[t["id"]], fees[0]) for t in initial]
                if name == selected:
                    runs["largest_fee"] = [adjust(t, fills[t["id"]], fees[1]) for t in initial]
                if name == "stripe32":
                    earlier = cases["native"][0]["results"][donor][ALL]
                    if fills != earlier["first_fills"]:
                        raise ValueError("native and stripe must fill the same homes")
                    if any(traffic[name][k]!=traffic["native"][k] for k in
                           ("positions","pi_MB","pieces","sd_MB","early_MB","demand_MB")):
                        raise ValueError("changed byte traffic or histories")
            prefix = reader+"_"+donor+"_"
            for name, rows in runs.items():
                sums = summaries[name] = clocks(rows, grade)
                metrics.update({prefix+name+"_"+k:v for k,v in sums.items()})
                if name != selected:
                    c = comparisons[name] = contrast(rows, runs[selected], grades)
                    for part in ("prefill_ms","decode_ms"):
                        c["summary"][part] = fmean(t[part] for t in rows)-fmean(t[part] for t in runs[selected])
                    metrics.update({prefix+"vs_"+name+"_"+k:v for k,v in c["summary"].items()})
            metrics.update({prefix+k:v for k,v in traffic[selected].items()})
            results[reader]["donors"][donor] = dict(summary=summaries, contrasts=comparisons,
                                                    traffic=traffic, turns=runs[selected])
    report = dict(evidence="SIM-CONDITIONAL", policy=ALL, results=results, group_count=fees[0],
                  max_group_count=fees[1], metrics=metrics,
                  method="Charge stage, post, entry, signed 16-band delta and exit through full HEAD instead of publication, PI contention and polling. Preserve ring checks and wraps. Full price for short groups.")
    out.write_text(json.dumps(report, allow_nan=False, separators=(",",":"))+"\n")


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("controls",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    evaluate(args.root,args.controls,args.out)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.181
