"""Score the matched cost of a wrapped SD publication under the full projection.

Input is the checked result from run_q8_mac replay pi-projection, a measured
ABBA time series. Poll observations only bound completion. No SD edge is
reconstructed from a CPU sample and no whole-token gain is implied.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from .v6_schedule import MS

MASK = (1 << 32)-1
PAGE = 131072


def ticks(a, b):
    span = (b-a) & MASK
    if span >= 1 << 31:
        raise ValueError("reversed timing interval")
    return span


def detail(arm, dense, geometry, file_lba):
    b = arm["case"].startswith("b")
    prices = arm["costs"]
    cross, post = arm["cross"], arm["post"]
    count = dense["counts"]
    if (b != bool(cross) or dense["mode"] != "adjusted" or
            (dense["global"]["winner"], dense["global"]["ties"]) != (15, 125) or
            sum(len(band["parts"]) for band in dense["bands"]) != 446 or
            sum(prices.values()) != arm["total"]):
        raise ValueError("expected adjusted 32k sweep and full wall partition")
    for phase, name in ((cross, "projection"), (post, "post")):
        if phase and [(d["id"], d["slot"], d["cart"], d["lba"]-file_lba)
                       for d in phase["descriptors"]] != [
                (d["id"], d["slot"], d["cart"], d["file_sector"]) for d in geometry[name]]:
            raise ValueError("observed descriptor differs from the frozen chooser")
    # Nested PI launches/joins are inside compute. Charge them once.
    sweep = dict(pi=count["pi_outside_compute"], consumer=count["compute_without_probe"],
                 probe=count["probe_count"], other=count["other"])
    if sum(sweep.values()) != prices["sweep"]:
        raise ValueError("sweep breakdown does not add up")
    early = dict(choose=0, prepare=0, stage=0, switch=prices["before"])
    seen = None
    if cross:
        choice = arm["choose"]
        early = dict(choose=ticks(choice["lo"], choice["hi"]),
                     prepare=ticks(choice["hi"], cross["stage0_lo"]),
                     stage=cross["stage"], switch=ticks(cross["post_hi"], dense["start"]))
        p = cross["polls"][0]
        # At least this many bytes have completed by the last read end.
        # Even if poll zero sees the full list this does not locate the raw end.
        upper = ticks(cross["post_lo"], cross["polls"][-1]["hi"])
        if upper == 0 or cross["pieces"] != [45, 18]:
            raise ValueError("invalid full list")
        seen = dict(first_ready=cross["first_ready"], first_raw=p["raw"], reads=cross["reads"],
                    first_lo=ticks(cross["post_hi"], p["lo"]),
                    complete_by=upper, minimum_mb_s=63*PAGE/(1000*upper*MS),
                    read_and_drain=cross["drain"], wait_after_first=ticks(p["hi"], cross["polls"][-1]["hi"]))
    if sum(early.values()) != prices["before"]:
        raise ValueError("unpriced pre-sweep work")
    late = dict(confirm=ticks(arm["confirm_lo"], arm["confirm_hi"]),
                post_entry=ticks(arm["confirm_hi"], arm["next_choice"]["lo"]),
                post_choose=ticks(arm["next_choice"]["lo"], arm["next_choice"]["hi"]),
                post_prepare=ticks(arm["next_choice"]["hi"], post["stage0_lo"]),
                post_stage=post["stage"], post_seen=post["seen"])
    if sum(late.values()) != prices["confirmed"]:
        raise ValueError("unpriced post-confirmation work")
    parts = dict(**early, **sweep, merge=prices["merge"], observe=prices["observe"], **late)
    return dict(case=arm["case"], wall=arm["total"], phases=prices, parts=parts,
                cross=seen, hits=count["hits"], post_reads=post["reads"],
                post_heads=[[p["head"]-post["first"], ticks(post["post_hi"], p["hi"])]
                            for p in post["polls"]])


def score(comparison, timing, geometry):
    if (comparison["mode"] != "image_c" or not comparison["timing_usable"] or
            [r["case"] for r in comparison["projection"]] != ["a0", "b1", "b2", "a3"]):
        raise ValueError("expected the four physical ABBA observations")
    rows = [detail(arm, dense, geometry, comparison["extent"]["file_lba"])
            for arm, dense in zip(comparison["projection"], comparison["cases"], strict=True)]
    pairs = []
    for i, (a, b) in enumerate(((0, 1), (3, 2))):
        y, x = rows[b], rows[a]
        def diff(k):
            return {key: value-x[k][key] for key, value in y[k].items()}
        total = y["wall"]-x["wall"]
        parts, phases = diff("parts"), diff("phases")
        if sum(parts.values()) != total or sum(phases.values()) != total:
            raise ValueError("contrasts fail to close")
        donor = timing["sweeps"][i]
        prior = dict(before=donor["tail_after_chooser"], sweep=donor["pressure"],
                     merge=0, observe=donor["added"]-donor["tail_after_chooser"]-donor["pressure"],
                     confirmed=0)
        shift = {k: v-prior[k] for k, v in phases.items()}
        pairs.append(dict(a=x["case"], b=y["case"], added=total, parts=parts,
                          phases=phases, first_head=y["cross"]["first_ready"],
                          changed_hits=y["hits"]-x["hits"], forecast=prior, residual=shift,
                          error=total-donor["added"]))
    metrics = dict(added_ms=mean(p["added"] for p in pairs)*MS,
                   residual_ms=mean(p["error"] for p in pairs)*MS,
                   projected_reads=63, projected_bytes=63*PAGE,
                   pre_choose_ms=mean(row["parts"]["choose"] for row in rows if row["cross"])*MS,
                   min_first_ready=min(p["first_head"] for p in pairs),
                   min_mb_s=min(row["cross"]["minimum_mb_s"] for row in rows if row["cross"]))
    for key in ("phases", "parts", "residual"):
        for label in pairs[0][key]:
            metrics[f"{key}_{label}_ms"] = mean(p[key][label] for p in pairs)*MS
    metrics["post8_mean_ms"] = mean(row["phases"]["confirmed"] for row in rows)*MS
    metrics["post8_reference_ms"] = timing["post8"]["total"]*MS
    metrics["chooser_control_ms"] = timing["pre_choose"]*MS
    return dict(rows=rows, pairs=pairs, metrics=metrics,
                scope="Count unless marked. Positive B minus A costs time. Alternating A/F pages only.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    c, t, g = (json.loads((args.root/x).read_bytes())
               for x in ("measured/comparison.json", "timing.json", "geometry.json"))
    report = score(c, t, g)
    if args.metrics:
        args.metrics.write_text(json.dumps(report["metrics"], indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
