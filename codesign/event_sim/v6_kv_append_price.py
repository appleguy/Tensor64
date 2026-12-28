"""Score V6KA and V6KT physical append and post-append reader intervals separately.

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
TILE_TARGET = "v6-attention-tiles"
TILE_ROM = "e8185b064ca437d20e78476a5d16a8c90374a3a28a1bb028d4071af1c86d9865"
TILE_ORDERS = {"reader": "fttftfft", "bridge": "iffi"}
TERMS = ("append", "gap", "wall", "total")


def _check(row, live, mode, rep, arm):
    if (row["live"], row["mode"], row["rep"], row["arm"], row["kv_bad"], row["out_bad"]) != (
            live, mode, rep, arm, 0, 0):
        raise ValueError("wrong KV sample order or arithmetic")
    start = row["append_start"]
    a, b, c = ((row[key]-start) % 2**32 for key in ("append_end", "start", "end"))
    if not 0 < a <= b < c < 2**31 or tuple(row[k] for k in TERMS) != (a, b-a, c-b, c):
        raise ValueError("inconsistent KV Count brackets")
    stages = (row["qk"], row["soft"], row["av"])
    if mode == "diag":
        if row["groups"] != 4 or min(stages) <= 0 or sum(stages) > row["wall"]:
            raise ValueError("invalid KV diagnostic")
    elif row["groups"] or any(stages):
        raise ValueError("KV lean sample contains diagnostic stamps")


def _pair(group, control, arm):
    """Compare adjacent AB or BA pairs, including the initial cold sample."""
    pairs = []
    for i in range(0, len(group), 2):
        ref, candidate = group[i:i+2]
        if ref["arm"] != control:
            ref, candidate = candidate, ref
        pairs.append({control+"_rep": ref["rep"], "candidate_rep": candidate["rep"],
                      **{k: ref[k]-candidate[k] for k in TERMS}})
    means = {tag: {k: fmean(t[k] for t in group if t["arm"] == tag) for k in TERMS}
             for tag in (control, arm)}
    return dict(candidate=arm, means=means, differences=pairs,
                saved={k: fmean(x[k] for x in pairs) for k in TERMS})


def score(capture_dict):
    """Keep each adjacent comparison's reference in its original timing group."""
    r = capture_dict
    data = r.get("result") or {}
    if r.get("target") == TILE_TARGET:
        target, rom, tag, build = TILE_TARGET, TILE_ROM, "V6KT", "v6kt28"
        orders, arms, diag_order = TILE_ORDERS, "fti", "ift"
        estimator = ("Lean arithmetic means. f and t from reader, i from bridge. "
                     "Paired reader f minus t and bridge i minus f use separate f samples.")
    else:
        target, rom, tag, build = TARGET, ROM, "V6KA", "v6ka28"
        orders, arms, diag_order = ORDERS, "hfu", "hfu"
        estimator = "Lean arithmetic means. h and f from main, u from unroll. Each pair is its own h minus candidate."
    if (r.get("status") != "complete" or r.get("evidence") != "physical-capture"
            or r.get("target") != target or r.get("state") != target or r.get("rom_zhash") != rom
            or not r.get("readback_verified") or not r.get("sram_before")
            or r["sram_before"] != r.get("sram_after") or not data.get("timing_usable")):
        raise ValueError(f"requires the physical {tag} capture")
    rows, brackets = data["cases"], data["brackets"]
    if (len(rows) != 117 or tuple(b["live"] for b in brackets) != LIVE
            or data["boot"]["count_hz"] != HZ or data["boot"]["build"] != build
            or data["terminal"] != f"{tag},END,cases=117,errors=0"):
        raise ValueError(f"incomplete or incompatible {tag} panel")
    metrics = dict(cases=len(rows), max_empty=max(max(b["pre_max"], b["post_max"]) for b in brackets))
    curves = {arm: {} for arm in arms}
    paired = {mode: {} for mode in orders}
    diag = {}
    index = 0
    for n in LIVE:
        key = str(n)
        for mode, order in orders.items():
            group = rows[index:index+len(order)]
            index += len(order)
            for rep, arm in enumerate(order):
                _check(group[rep], n, mode, rep, arm)
            control, candidate = order[:2]
            result = paired[mode][key] = _pair(group, control, candidate)
            for arm in (control, candidate):
                # The first group owns the curve for the shared arm. Retain
                # the other group's timing only for its own adjacent pairs.
                if key in curves[arm]:
                    continue
                curve = curves[arm][key] = result["means"][arm]
                for term in ("wall", "append", "total"):
                    metrics[f"{arm}_{n}_{term}"] = curve[term]
            for term in TERMS:
                metrics[f"{mode}_{n}_saved_{term}"] = result["saved"][term]
        if n in DIAG:
            diag[key] = {}
            for rep, arm in enumerate(diag_order):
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
    return dict(evidence="MEASURED-PHYS", target=target, rom_zhash=rom, hz=HZ, units="Count",
                timing="wall covers QK, all softmax calls and AV for one layer. total includes append, gap and wall.",
                estimator=estimator,
                curves=curves, paired=paired, diag=diag, metrics=metrics, brackets=brackets)


def interpolate(score, arm, live):
    """Return reader Count only. Clamp to sampled endpoints and preserve the 64→65 seam."""
    if arm not in score["curves"] or type(live) is not int:
        raise ValueError("KV reader needs a known arm and integer live length")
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


# paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.123 and .126
