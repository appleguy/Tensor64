"""Post-append CPU attention. Time the whole call once, preserve stage shares."""
from argparse import ArgumentParser
import json
from math import ceil
from statistics import fmean
import sys

from .sc64_joint_service import MHZ

N = (4, 8, 16, 32, 64, 96, 127, 128)
PARTS = ("qk","soft","av")
ARMS = ("scalar","grouped")
ROM = "69ca36a825431c8164c351fe3961359afbb086d411ae04ddd20fb49bf306a694"


def score(receipt):
    if (receipt.get("status") != "complete" or receipt.get("evidence") != "physical-capture"
            or receipt.get("target") != "v6-attention" or receipt.get("state") != "v6-attention"
            or receipt.get("rom_zhash") != ROM or not receipt.get("readback_verified")
            or not receipt.get("sram_before") or receipt["sram_before"] != receipt.get("sram_after")
            or not receipt["result"].get("timing_usable")):
        raise ValueError("requires the physical V6 attention capture")
    data = receipt["result"]
    cases, metrics = {}, {}
    rows = data["cases"]
    if len(rows) != 8*len(N):
        raise ValueError("wrong panel length")
    wins = []
    for j,n in enumerate(N):
        samples = rows[8*j:8*j+8]
        lean, stamped = samples[:4], samples[4:]
        for mode,group in (("lean",lean),("stamped",stamped)):
            for i,(t,a) in enumerate(zip(group,("scalar","grouped","grouped","scalar"),strict=True)):
                if ((t["live"],t["rep"],t["mode"],t["arm"],t["bad"]) != (n,i,mode,a,0)
                    or not 0 < t["wall"] < 2**31
                    or (t["end"]-t["start"])%2**32 != t["wall"]):
                    raise ValueError("incorrect order, outputs or counter")
        case = {}
        for arm in ARMS:
            walls = [t["wall"] for t in lean if t["arm"] == arm]
            s = {key:fmean(t[key] for t in stamped if t["arm"] == arm)
                 for key in (*PARTS,"wall")}
            use = sum(s[k] for k in PARTS)
            if min(s.values()) <= 0 or use > s["wall"]:
                raise ValueError("broken stage coverage")
            wall = fmean(walls)
            case[arm] = dict(wall=wall, samples=walls, stamped=s, other=s["wall"]-use,
                             stamped_minus_lean=s["wall"]-wall)
            metrics[f"{arm}_{n}_ms"] = wall/(1000*MHZ)
            for k in PARTS:
                metrics[f"{arm}_{n}_{k}_stamped_count"] = s[k]
        paired = [lean[x]["wall"]-lean[y]["wall"] for x,y in ((0,1),(3,2))]
        wins.extend(paired)
        case.update(paired_saving=paired, saving=fmean(paired),
                    fractional_saving=fmean(paired)/case["scalar"]["wall"])
        metrics[f"saved_{n}_ms"] = fmean(paired)/(1000*MHZ)
        metrics[f"saved_{n}_fraction"] = case["fractional_saving"]
        cases[str(n)] = case
    metrics.update(lean_pairs=len(wins), wins=sum(x>0 for x in wins), losses=sum(x<0 for x in wins),
                   compared_count=len(rows), max_empty=max(max(t["pre_max"],t["post_max"])
                                                        for t in data["brackets"]))
    return dict(evidence="MEASURED-PHYS", rom_zhash=ROM, hz=int(MHZ*1e6),
                timing="12 heads, one layer after FP16 append. CP0 Count, resident, no PI.",
                cases=cases, metrics=metrics, brackets=data["brackets"])


def interpolate(panel, arm, live):
    """Use the lean wall once. Split by stamped ratios only for scheduling."""
    if not 1 <= live <= 128 or arm not in ARMS:
        raise ValueError("unknown arm or out-of-range live position")
    hi = next(n for n in N if n >= live)
    lo = max((n for n in N if n <= live), default=N[0])
    # Shorter than four keeps the observed four-position price.
    def at(n):
        sample = panel["cases"][str(n)][arm]
        stamps = sample["stamped"]
        scale = sample["wall"]/sum(stamps[key] for key in PARTS)
        return [stamps[key]*scale for key in PARTS]
    t = 0 if hi == lo else (live-lo)/(hi-lo)
    raw = [x*(1-t)+y*t for x,y in zip(at(lo),at(hi),strict=True)]
    full = ceil(sum(raw)-1e-7)
    qk, soft = round(raw[0]), round(raw[1])
    return qk,soft,full-qk-soft


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(score(json.load(sys.stdin)), allow_nan=False, indent=2))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
