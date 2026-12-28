"""Price a physical Q4BG CPU band in four matched triplets, excluding setup and USB."""
import json
from statistics import median
import sys

from scripts import tinybrain_q4_bands_log as guest
from .v6_stream_price import HZ, validated


def score(capture, idle):
    mode, result = validated(capture)
    if (mode != "tinybrain-q4-bands" or capture["action"] != "capture"
            or idle["target"] != "idle" or idle["action"] != "restore"
            or idle["status"] != "complete" or idle["evidence"] != "physical-capture"
            or idle["terminal"] != "SAVE_DMA_COMPLETE,DONE" or not idle["result"]["idle"]
            or not idle["readback_verified"] or idle["sram_before"] != capture["sram_after"]
            or idle["sram_after"] != idle["sram_before"]):
        raise ValueError("expected Q4BG followed by verified idle")
    # Re-use the runner's raw checks, including exact order, guards and Count wrap.
    parsed = guest.verify([result["boot"], result["plan"],
                           *(c["raw"] for c in result["cases"]), capture["terminal"]])
    if result != parsed:
        raise ValueError("Q4BG result and original lines disagree")
    rows = parsed["cases"]
    metrics = {"cases": len(rows), "compared_words": 241*23*len(rows)}
    samples = {}
    for arm in "srw":
        work = [c["work"] for c in rows if c["arm"] == arm]
        if min(work) <= 0:
            raise ValueError("empty interval")
        setup = [c["setup"] for c in rows if c["arm"] == arm]
        samples[arm] = dict(count=work, setup_count=setup)
        metrics[arm+"_median_s"] = median(work)/HZ
    groups = [{r["arm"]: r["work"] for r in rows[i:i+3]} for i in range(0, 12, 3)]
    effects = {}
    for base, arm in ("sr", "rw", "sw"):
        key = base+"_to_"+arm
        diffs = [g[base]-g[arm] for g in groups]
        fractions = [diff/g[base] for g, diff in zip(groups, diffs)]
        effects[key] = dict(saved_count=diffs, saved_fraction=fractions)
        metrics.update({key+"_median_s": median(diffs)/HZ,
                        key+"_min_s": min(diffs)/HZ, key+"_max_s": max(diffs)/HZ,
                        key+"_median_pct": 100*median(fractions),
                        key+"_wins": sum(d > 0 for d in diffs)})
    return dict(scope="physical CPU fixture only, 241x768 Q4_K x23 prompts, no card or PI",
                arms=dict(s="scalar", r="spaced row-major", w="spaced pair across band"),
                hz=HZ, metrics=metrics, samples=samples, paired=effects, groups=groups,
                source=capture["revision"], rom=capture["rom_zhash"],
                idle=idle["terminal"])


if __name__ == "__main__":
    print(json.dumps(score(*json.load(sys.stdin)), indent=2))
