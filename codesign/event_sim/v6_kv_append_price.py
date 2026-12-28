"""Score V6KA physical append and post-append attention intervals separately.

Run python -m codesign.event_sim.v6_kv_append_price < capture.json.
Curves use lean calls only. Positive paired differences mean time saved.
"""
from argparse import ArgumentParser
import json
from math import ceil
from statistics import fmean
import sys


TARGET = "v6-attention-append"
ROM = "b3006447b8957226347e5c07e48dc15668191a839830a99081e2f87ed3377194"
HZ = 46_875_000
LIVE = (4, 8, 16, 32, 64, 65, 96, 127, 128)
DIAG = (64, 65, 128)
ORDERS = {"main": "hffhfhhf", "unroll": "huuh"}
TERMS = ("append", "gap", "wall", "total")


def _check(row, live, mode, rep, arm):
    if (row["live"], row["mode"], row["rep"], row["arm"], row["kv_bad"], row["out_bad"]) != (
            live, mode, rep, arm, 0, 0):
        raise ValueError("wrong V6KA order or arithmetic")
    start = row["append_start"]
    a, b, c = ((row[key]-start) % 2**32 for key in ("append_end", "start", "end"))
    if not 0 < a <= b < c < 2**31 or tuple(row[k] for k in TERMS) != (a, b-a, c-b, c):
        raise ValueError("inconsistent V6KA Count brackets")
    stages = (row["qk"], row["soft"], row["av"])
    if mode == "diag":
        if row["groups"] != 4 or min(stages) <= 0 or sum(stages) > row["wall"]:
            raise ValueError("invalid V6KA diagnostic")
    elif row["groups"] or any(stages):
        raise ValueError("V6KA lean sample contains diagnostic stamps")


def _pair(group, arm):
    """Compare adjacent AB or BA pairs, including the initial cold sample."""
    pairs = []
    for i in range(0, len(group), 2):
        h, candidate = group[i:i+2]
        if h["arm"] != "h":
            h, candidate = candidate, h
        pairs.append(dict(h_rep=h["rep"], candidate_rep=candidate["rep"],
                          **{k: h[k]-candidate[k] for k in TERMS}))
    means = {tag: {k: fmean(t[k] for t in group if t["arm"] == tag) for k in TERMS}
             for tag in ("h", arm)}
    return dict(candidate=arm, means=means, differences=pairs,
                saved={k: fmean(x[k] for x in pairs) for k in TERMS})


def score(capture_dict):
    """Take a verified physical receipt. Keep the unroll control in its own comparison."""
    r = capture_dict
    data = r.get("result") or {}
    if (r.get("status") != "complete" or r.get("evidence") != "physical-capture"
            or r.get("target") != TARGET or r.get("state") != TARGET or r.get("rom_zhash") != ROM
            or not r.get("readback_verified") or not r.get("sram_before")
            or r["sram_before"] != r.get("sram_after") or not data.get("timing_usable")):
        raise ValueError("requires the physical V6KA capture")
    rows, brackets = data["cases"], data["brackets"]
    if (len(rows) != 117 or tuple(b["live"] for b in brackets) != LIVE
            or data["boot"]["count_hz"] != HZ or data["boot"]["build"] != "v6ka28"
            or data["terminal"] != "V6KA,END,cases=117,errors=0"):
        raise ValueError("incomplete or incompatible V6KA panel")
    metrics = dict(cases=len(rows), max_empty=max(max(b["pre_max"], b["post_max"]) for b in brackets))
    curves = {arm: {} for arm in "hfu"}
    paired = {mode: {} for mode in ORDERS}
    diag = {}
    index = 0
    for n in LIVE:
        key = str(n)
        for mode, order in ORDERS.items():
            group = rows[index:index+len(order)]
            index += len(order)
            for rep, arm in enumerate(order):
                _check(group[rep], n, mode, rep, arm)
            candidate = order[1]
            result = paired[mode][key] = _pair(group, candidate)
            for tag in ("h", "f") if mode == "main" else ("u",):
                curve = curves[tag][key] = result["means"][tag]
                for term in ("wall", "append", "total"):
                    metrics[f"{tag}_{n}_{term}"] = curve[term]
            for term in TERMS:
                metrics[f"{mode}_{n}_saved_{term}"] = result["saved"][term]
        if n in DIAG:
            diag[key] = {}
            for rep, arm in enumerate("hfu"):
                row = rows[index]
                index += 1
                _check(row, n, "diag", rep, arm)
                diag[key][arm] = row
    for mode, panel in paired.items():
        pairs = [p for v in panel.values() for p in v["differences"]]
        metrics[mode+"_pairs"] = len(pairs)
        for term in ("wall", "total"):
            metrics[f"{mode}_{term}_wins"] = sum(p[term] > 0 for p in pairs)
            metrics[f"{mode}_{term}_losses"] = sum(p[term] < 0 for p in pairs)
    return dict(evidence="MEASURED-PHYS", target=TARGET, rom_zhash=ROM, hz=HZ, units="Count",
                timing="wall covers QK, all softmax calls and AV for one layer. total includes append, gap and wall.",
                estimator="Lean arithmetic means. h and f from main, u from unroll. Each pair is its own h minus candidate.",
                curves=curves, paired=paired, diag=diag, metrics=metrics, brackets=brackets)


def interpolate(score, arm, live):
    """Return reader Count only. Clamp to sampled endpoints and preserve the 64→65 seam."""
    if arm not in ("h", "f", "u") or type(live) is not int:
        raise ValueError("V6KA needs a known arm and integer live length")
    n = max(LIVE[0], min(live, LIVE[-1]))
    upper = next(i for i, k in enumerate(LIVE) if k >= n)
    curve = score["curves"][arm]
    hi = LIVE[upper]
    if hi == n:
        return ceil(curve[str(hi)]["wall"])
    lo = LIVE[upper-1]
    return ceil(((hi-n)*curve[str(lo)]["wall"] + (n-lo)*curve[str(hi)]["wall"])/(hi-lo))


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(score(json.load(sys.stdin)), allow_nan=False, indent=2))


# paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.123
