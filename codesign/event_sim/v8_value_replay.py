"""Rank bound4 V kernels on the checked T4/T5 cold publication changes."""
import argparse
import json
from pathlib import Path
from statistics import mean

from codesign.tick_e2e.issue_choice import choose_kernel_schedule
from codesign.tick_e2e.whole_split import check, exposed_cold_sd

KERNELS = ("v-a12-stock", "v-a12-paired", "v-a12-paired-fold")
CORE_PER_PROJECT = (12768, 9312, 9312)
SCHEDULES = {"base": (False, False), "t4": (True, False),
             "t5": (False, True), "t4+t5": (True, True)}


def read(path):
    return json.loads(path.read_text())


def early_ordinals(actions, count):
    check(actions, count)
    positions = {(ordinal, op): i for i, (ordinal, op, _, _) in enumerate(actions)}
    return {i for i in range(1, count)
            if positions[i, "SD_ISSUE"] < positions[i - 1, "USE"]}


def attention_edges(forecast, patch):
    """Use linked changed cuts and the unchanged internal V→V opportunities."""
    runs = {row["layer"]: row for row in patch["attention_runs"]}
    audit = {row["layer"]: row for row in patch["layer_audit"]}
    rows = []
    for l, run in runs.items():
        early = early_ordinals(run["actions"], run["count"])
        cuts = set(audit[l]["early_cross_cuts"])
        prices = [row for row in forecast["rows"] if row["layer"] == l]
        if {row["boundary"] for row in prices} != cuts or not cuts <= early:
            raise ValueError("T4 cut set does not match the linked actions")
        rows.extend(dict(row, changed=True) for row in prices)
        counts = audit[l]["packets"]
        start = counts["q"] + counts["k"]
        for i in range(start + 1, start + counts["v"]):
            if i not in early or i in cuts:
                raise ValueError("unexpected internal V publication")
            # All A12 V bands have identical padded geometry on this binding.
            service, = {row["price_sd"] for row in prices if row["role"] == "v"}
            rows.append(dict(layer=l, boundary=i, prior_role="v", role="v",
                             price_sd=service, changed=False))
    return rows


def expert_edges(factorial, patch, rate):
    allowed = {}
    for layer in patch["changes"]:
        eligible = set()
        for chunk in layer["chunks"]:
            if chunk.get("actions"):
                eligible.update(chunk["first"] + i for i in early_ordinals(
                    chunk["actions"], chunk["count"]))
        allowed[layer["layer"]] = eligible
    rows = factorial["comparisons"]["base-expert"]["evidence"]
    result = read(Path(rows[0]["path"]))["result"]
    witnesses = read(Path(rows[1]["path"]))["result"]["t5"]
    previous = {(r["slot"], r["l"], r["e"], r["band"], r["lba"]): r for r in result["t5"]}
    edges = []
    for r in witnesses:
        key = tuple(r[k] for k in ("slot", "l", "e", "band", "lba"))
        old = previous.pop(key)
        # The receipt names the next band whose post crossed its predecessor.
        if r["states"] != 16 or old["states"] != 8 or r["band"] not in allowed[r["l"]]:
            raise ValueError("T5 witness does not match the linked actions")
        edges.append(dict(layer=r["l"], slot=r["slot"], expert=r["e"], band=r["band"],
                          price_sd=round(rate * r["n"] * 512),
                          price_use=(old["release"] - old["use"]) & 0xffffffff))
    if previous:
        raise ValueError("incomplete T5 witness")
    return edges


def receipt_prices(ab, bc):
    arms = [[row["raw"][0] for row in ab["value"]],
            [row["raw"][1] for row in ab["value"]],
            [row["raw"][1] for row in bc["value"]]]
    if any(x != y for x, y in zip(arms[1], (r["raw"][0] for r in bc["value"]), strict=True)):
        raise ValueError("A/B and B/C did not share the same paired control")
    return arms


def replay(attention, expert, arms, *, attention_scale=1, expert_scale=1):
    candidates = {}
    details = {}
    for kernel, core, phases in zip(KERNELS, CORE_PER_PROJECT, arms, strict=True):
        cold_v_use = round(phases[0]["body"] / phases[0]["bands"])
        for name, (t4, t5) in SCHEDULES.items():
            attn_sd = sum(exposed_cold_sd(round(r["price_sd"] * attention_scale),
                                         cold_v_use if r["prior_role"] == "v" else r["price_use"],
                                         early=t4 or not r["changed"]) for r in attention)
            expert_sd = sum(exposed_cold_sd(round(r["price_sd"] * expert_scale),
                                           r["price_use"], early=t5) for r in expert)
            key = (kernel, name)
            candidates[key] = dict(rsp_cycles=core * sum(p["jobs"] for p in phases),
                                   kernel_ticks=sum(p["body"] for p in phases),
                                   sd_ticks=attn_sd + expert_sd, pi_ticks=0, other_ticks=0)
            details[key] = dict(attention_sd_ticks=attn_sd, expert_sd_ticks=expert_sd,
                                cold_v_band_use_ticks=cold_v_use)
    selected, audit = choose_kernel_schedule(candidates, (KERNELS[0], "base"))
    return dict(value_kernel=selected[0], schedule=selected[1],
                candidates=[dict(value_kernel=k[0], schedule=k[1], **v, **details[k])
                            for k, v in audit.items()])


def fit_group_scale(edges, target, use):
    """Observed-count sensitivity for one exact group, not a device rate."""
    if sum(use(r) for r in edges if r["price_sd"] > 0) < target:
        raise ValueError("group observation exceeds all available consumer windows")
    lo, hi = 0, 1
    def saved(scale):
        return sum(min(round(scale * r["price_sd"]), use(r)) for r in edges)
    while saved(hi) < target:
        hi *= 2
    for _ in range(48):
        mid = (lo + hi) / 2
        if saved(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="unified-console evidence root")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root
    evidence = root / "q6d-full-credits-20261230"
    forecast = read(root / "console-t4-all-20261230/SIM-FORECAST.json")
    patch = read(root / "console-t4-all-20261230/attention-action-patch.json")
    t5 = read(root / "console-t5-20261230/expert-action-patch.json")
    if patch["base_bundle"] != t5["base_bundle"]:
        raise ValueError("patches target different controls")
    factorial = read(evidence / "t4/SIM-SCORE-FACTORIAL.json")
    ab = read(evidence / "value/SIM-SCORE-A-B.json")
    bc = read(evidence / "value/SIM-SCORE-B-C.json")
    arms = receipt_prices(ab, bc)
    attention = attention_edges(forecast, patch)
    expert = expert_edges(factorial, t5, mean(forecast["sd_ticks_per_byte"]))
    warm = [len(p) - 1 for p in arms]
    if len(set(warm)) != 1 or len(attention) != 96 or len(expert) != 64:
        raise ValueError("receipt or action coverage differs from the bound4 comparison")
    terminal_hz = ab["hz"]
    count_per_ms = terminal_hz / 1000
    contrasts = factorial["contrasts"]
    attn_goal = round(factorial["observed_group_price"]["mean_ms_saved"] * count_per_ms)
    expert_goal = round(-mean(contrasts[k]["expert_sd_ms"] for k in
                              ("base-expert", "attn-both")) * count_per_ms)
    a_v_use = round(arms[0][0]["body"] / arms[0][0]["bands"])
    attn_scale = fit_group_scale([r for r in attention if r["changed"]], attn_goal,
                                 lambda r: a_v_use if r["prior_role"] == "v" else r["price_use"])
    expert_scale = fit_group_scale(expert, expert_goal, lambda r: r["price_use"])
    singletons = replay(attention, expert, arms)
    fitted = replay(attention, expert, arms, attention_scale=attn_scale, expert_scale=expert_scale)
    if (singletons["value_kernel"], singletons["schedule"]) != (fitted["value_kernel"], fitted["schedule"]):
        raise ValueError("kernel selection changes under group exposure sensitivity")
    def schedule_gain(case, kernel):
        costs = {r["schedule"]: r["total_ticks"] for r in case["candidates"]
                 if r["value_kernel"] == kernel}
        return costs["base"] - costs["t4+t5"]

    window_delta = schedule_gain(fitted, KERNELS[2]) - schedule_gain(fitted, KERNELS[0])
    output = dict(program={"v_kernel": fitted["value_kernel"]}, schedule=fitted["schedule"],
                  objective_scope="V projected body plus exposed SD on changed T4/T5 cuts and internal V cuts",
                  common_costs="unchanged PI, other CPU, remaining SD and controls excluded equally",
                  v_receipts=[ab["evidence"][0], ab["evidence"][1], bc["evidence"][1]],
                  clock_hz=terminal_hz, attention=attention, expert=expert,
                  singleton=singletons, fitted=fitted,
                  group_sensitivity=dict(attention_scale=attn_scale, expert_scale=expert_scale,
                                         attention_saved_ticks=attn_goal, expert_saved_ticks=expert_goal),
                  fixed_c_pair_forecast=dict(
                      modeled_singleton_gain_ticks=schedule_gain(singletons, KERNELS[2]),
                      v_window_change_ticks=window_delta,
                      whole_gain_ms=-contrasts["base-both"]["whole_ms"] + window_delta / count_per_ms,
                      prefill_gain_ms=-contrasts["base-both"]["prefill_ms"] + window_delta / count_per_ms,
                      no_warm_gain_credited=True),
                  author="tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d")
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
