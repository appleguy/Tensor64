"""Score the resident K144 prefix ABBA capture against the two v6 service profiles.

Input is the result of run_q8_mac.py replay sd-chain-prefix, after verification.
A physical observed HEAD bounds availability and is never an SD data timestamp.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

TICKS_PER_MS = 46_875
BREAKDOWN = ("consume", "gate", "pi_exposed", "post", "poll", "outside")
NAMES = ("cold0", "pin1", "pin2", "cold3")


def measured(case):
    return dict(wall=case["total_count"], consume=case["consumer_count"], gate=case["gate_count"],
                post=case["issue_count"], poll=case["observe_count"], outside=case["unmarked_count"],
                pi_exposed=case["exposed_pi_count"], first_ready=case["first_ready"],
                first_head=case["first_head"], b_post=case["publications"][1]["end"],
                b_ready=case["b_first_ready"], last_head=case["d_last_head"],
                tail=case["total_count"] - case["d_last_head"])


def predicted(arm):
    c = arm["count"]
    events = arm["events"]
    posts = [e for e in events if e["kind"] == "post"]
    ready = {e["band"]: e["end"] for e in events if e["kind"] == "pi"}
    head = next(e for e in events if e["kind"] == "head" and e["after"])
    return dict(wall=c["wall"], consume=c["consume"], gate=c["gate"], post=c["post"],
                poll=c["poll"], outside=c["idle"], pi_exposed=c["pi_exposed"],
                first_ready=ready[0], first_head=head["end"], b_post=posts[1]["end"],
                b_ready=ready[28], last_head=c["last_head"], tail=c["wall"] - c["last_head"])


def difference(a, b):
    return {key: a[key] - b[key] for key in a}


def result(comparison, schedule):
    cases = comparison["cases"]
    if (comparison["mode"] != "image_c" or not comparison["timing_usable"]
            or tuple(c["case"] for c in cases) != NAMES):
        raise ValueError("need the verified cold/pin/pin/cold Image C measurement")
    profiles = schedule["treatment"]
    if len(profiles) != 2 or schedule["ticks_per_second"] != 1000 * TICKS_PER_MS:
        raise ValueError("need two paired profiles with the N64 Count clock")
    measured_rows = []
    for case, pages in zip(cases, (0, 1, 1, 0)):
        if (case["pinned_bytes"] != 131072*pages or len(case["observed_ticks"]) != 40-pages
                or case["kernel"]["mode"] != "resident" or len(case["preloads"]) != 8):
            raise ValueError("wrong treatment or activation path")
        row = measured(case)
        measured_rows.append(row)
        if sum(row[k] for k in BREAKDOWN) != row["wall"]:
            raise ValueError("physical wall does not close")
        if case["buffers"]["addresses"] != cases[0]["buffers"]["addresses"]:
            raise ValueError("RAM placement changed across the comparison")

    pairs = []
    for profile, (left, right) in zip(profiles, ((0, 1), (3, 2))):
        a, b = cases[left], cases[right]
        control, test = profile["arms"]["0"], profile["arms"]["256"]
        observed = difference(measured_rows[left], measured_rows[right])
        forecast = difference(predicted(control), predicted(test))
        details = {}
        for case, arm in ((a, control), (b, test)):
            fc = predicted(arm)
            if sum(fc[k] for k in BREAKDOWN) != fc["wall"]:
                raise ValueError("modeled wall does not close")
            launches = set(case["launch_ids"])
            posts = [e for e in arm["events"] if e["kind"] == "post"]
            details[case["case"]] = dict(
                residual=difference(measured(case), fc),
                posts=[p["band"] for p in case["publications"]],
                predicted_posts=[p["band"] for p in posts],
                missing=sorted(set(arm["launches"]) - launches),
                extra=sorted(launches - set(arm["launches"])))
        pairs.append(dict(cases=[a["case"], b["case"]], profile=profile["profile"],
                          actual_saving=observed, predicted_saving=forecast,
                          residual=difference(observed, forecast), detail=details,
                          gained=sorted(set(b["launch_ids"]) - set(a["launch_ids"])),
                          lost=sorted(set(a["launch_ids"]) - set(b["launch_ids"]))))
    metrics = {}
    for field in ("actual_saving", "predicted_saving", "residual"):
        for key in pairs[0][field]:
            metrics[field + "_" + key] = mean(p[field][key] for p in pairs)
    metrics["saved_ms"] = metrics["actual_saving_wall"] / TICKS_PER_MS
    metrics["saved_pct"] = 100 * metrics["actual_saving_wall"] / mean(
        measured_rows[i]["wall"] for i in (0, 3))
    metrics["saved_with_kernel"] = mean(cases[i]["with_kernel"] - cases[j]["with_kernel"]
                                        for i, j in ((0, 1), (3, 2)))
    return dict(units="Count unless named", saving="cold minus pin", residual="actual minus forecast",
                scope="One warmed page of the first A only. No recorder or raw SD timestamp.",
                breakdown=BREAKDOWN, pairs=pairs, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    report = result(json.loads(args.comparison.read_bytes()), json.loads(args.schedule.read_bytes()))
    if args.metrics:
        args.metrics.write_text(json.dumps(report["metrics"], indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
