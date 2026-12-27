"""Opt-in v6 projection using measured full-head and expert-chain receipts."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import mean

from .image_c_sd_gated_history import BITS, COMBINE_COUNT
from .tinybrain_v6 import (
    LAYERS, TICK_HZ, TOP, W8_MMAC_S, dense_cart_placement, dense_embedding_pi,
    count32_elapsed, dense_head_full, dense_head_through_merge, experts, fixed_body, policies,
)
from .v6_trace import read_trace


def checked_cases(receipt, order):
    cases = receipt["cases"]
    if (receipt["mode"] != "image_c" or receipt["timing_usable"] is not True
            or tuple(case["arm"] for case in cases) != order):
        raise ValueError("expected the matched Image C cases in measured order")
    return cases


def resident_head(receipt):
    order = ("retimed", "adjusted", "adjusted", "retimed")
    if (receipt["rows"] != 32_000 or receipt["timing_scope"] != "band"
            or receipt["board"]["bytes"] != 104_448):
        raise ValueError("expected the full dense head geometry")
    cases = checked_cases(dict(receipt, cases=[
        dict(c, arm=c["mode"]) for c in receipt["cases"]]), order)
    prep = receipt["vector_prep"]["total"]
    result = {}
    for arm in dict.fromkeys(order):
        rows = []
        for case in (c for c in cases if c["mode"] == arm):
            kernel, activation, merge = (case[key] for key in ("kernel", "activation", "global"))
            through_merge = dense_head_through_merge(case)
            k0, k1, a0, a1 = (count32_elapsed(row[key], case["start"])
                              for row in (kernel, activation) for key in ("lo", "hi"))
            if (len(case["bands"]) != 250 or case["ok"] != 1 or prep < 0
                    or not k0 >= k1 >= a0 >= a1 > 0
                    or k0 + through_merge >= 1 << 31
                    or activation["preload"] != (1536 if arm == "adjusted" else 0)
                    or (k0 - k1, a0 - a1) != (kernel["total"], activation["total"])):
                raise ValueError("invalid full-head timing boundaries")
            rows.append(dict(band=case["total"], prep=prep, kernel=kernel["total"],
                             activation=activation["total"], merge=merge["total"],
                             merge_gap=merge["gap"]))
        result[arm] = {key: mean(r[key] for r in rows) for key in rows[0]}
        result[arm]["total"] = sum(result[arm].values())
        if result[arm]["total"] != receipt[arm]["with_prep_kernel_activation_and_merge"]:
            raise ValueError("full-head total does not match the measured boundaries")
    return result


def cold_chain_cases(short, four):
    lengths = checked_cases(short, tuple(f"len{i}" for i in (1, 2, 3, 4, 4, 3, 2, 1)))
    arms = checked_cases(four, ("tile", "resident", "resident", "tile"))
    if [x["offset"] for x in four["files"]] != [4896, 7344, 4896, 7344]:
        raise ValueError("expected the matched four-cold source windows")
    for case, length in zip(lengths + arms, (1, 2, 3, 4, 4, 3, 2, 1, 4, 4, 4, 4), strict=True):
        if (case["policy"] != "single" or len(case["consumer_spans"]) != 28 * length
                or len(case["transfers"]) != 37 * length or len(case["gate_spans"]) != length
                or case["total_count"] != case["consumer_spans"][-1]["end"]):
            raise ValueError("expected complete single-slot gated expert walls")
    historic = [0] + [mean(c["total_count"] for c in lengths if c["arm"] == f"len{i}")
                      for i in range(1, TOP + 1)]
    result = {"historical": dict(wall=historic, setup=0)}
    for arm in ("tile", "resident"):
        cases = [c for c in arms if c["arm"] == arm]
        if any(c["sectors_per_descriptor"] != [144] + [256] * 9
               or len(c["observed_ticks"]) != 40
               or c["with_kernel"] != c["total_count"] + c["kernel_count"]
               for c in cases):
            raise ValueError("expected K144 with one separately timed kernel selection")
        result[arm] = dict(wall=historic[:TOP] + [mean(c["total_count"] for c in cases)],
                           setup=mean(c["kernel_count"] for c in cases))
    return result


def hot_chain_cases(receipt):
    cases = checked_cases(receipt, ("tile", "resident", "resident", "tile"))
    result = {}
    for arm in ("tile", "resident"):
        matching = [case for case in cases if case["arm"] == arm]
        for case in matching:
            ends = [case[f"prefix_{i}"] for i in range(1, TOP + 1)]
            if (ends != sorted(ends) or ends[-1] != case["total_count"]
                    or len(case["consumer_spans"]) != 112 or len(case["transfers"]) != 148
                    or len(case["gate_spans"]) != 4 or case["look_count"] != 108
                    or case["issue_count"] or case["observe_count"]):
                raise ValueError("expected the no-SD matched all-hot expert prefixes")
        result[arm] = dict(prefix=[0] + [mean(c[f"prefix_{i}"] for c in matching)
                                          for i in range(1, TOP + 1)],
                           setup=mean(c["kernel_count"] for c in matching))
    return result


def layer_components(counts, tokens, cold, hot, *, hot_setup=0):
    """Sum disjoint wall regions and charge a kernel selector once per replaced layer."""
    return dict(
        cold=sum(n * wall for n, wall in zip(counts, cold["wall"], strict=True)) / tokens,
        hot=sum(n * hot[TOP - m] for m, n in enumerate(counts)) / tokens,
        expert_setup=(counts[TOP] * cold["setup"] + sum(counts[:TOP]) * hot_setup) / tokens,
        combine=COMBINE_COUNT * sum(counts) / tokens,
    )


def compare(control, baseline_head, full_head, short_chain, four_chain, hot_chain=None):
    steady = [step for seq in control.values() for step in seq[1:]]
    sequences = {name: [step.layers for step in seq[1:]] for name, seq in control.items()}
    if not steady:
        raise ValueError("expected steady routed steps after prefill")
    historical_head = mean(dense_head_full(baseline_head)["with_prep_and_merge_count"]["retimed"])
    head = resident_head(full_head)
    cold = cold_chain_cases(short_chain, four_chain)
    hot = hot_chain_cases(hot_chain) if hot_chain is not None else {}
    hot_dag = experts(BITS, 1, "image_c", W8_MMAC_S, 0)
    proxy = [0] + [hot_dag.span(f"bundle{i}.down.704.dot").end for i in range(TOP)]
    models = {"historical": (historical_head, "historical"),
              "matched_tile": (head["retimed"]["total"], "tile"),
              "resident": (head["adjusted"]["total"], "resident")}
    layouts = {}
    for layout, bounded in (("full_usb", False), ("bounded_usb", True)):
        placement = dense_cart_placement(bounded_usb=bounded)
        embedding = mean(dense_embedding_pi(step.input_id, placement["head"][0]) for step in steady)
        counts = {policy: Counter() for policy in ("static", "lru")}
        for _, _, histories, _ in policies(sequences, (placement["hot_slots"],), False):
            for policy, rows in histories.items():
                counts[policy].update(m for row in rows for m in row)
        histories = {}
        for policy, histogram in counts.items():
            buckets = [histogram[i] for i in range(TOP + 1)]
            scenarios = {}
            for name, (head_count, arm) in models.items():
                components = layer_components(buckets, len(steady), cold[arm], proxy)
                variants = {name: components}
                if arm in hot:
                    all_hot_share = buckets[0] / len(steady)
                    variants[name + "_all_hot_only"] = dict(
                        components,
                        hot=components["hot"] + all_hot_share * (hot[arm]["prefix"][-1] - proxy[-1]),
                        expert_setup=components["expert_setup"] + all_hot_share * hot[arm]["setup"],
                    )
                    variants[name + "_serial_hot_prefix"] = layer_components(
                        buckets, len(steady), cold[arm], hot[arm]["prefix"], hot_setup=hot[arm]["setup"])
                for variant, layers in variants.items():
                    terms = dict(layers, head=head_count, embedding_pi=embedding,
                                 final_norm=ceil(160 * TICK_HZ / 1e6))
                    by_context = {}
                    for context in (128, 384):
                        detail = dict(terms, fixed_body=fixed_body(context, "image_c", W8_MMAC_S))
                        ms = sum(detail.values()) * 1000 / TICK_HZ
                        historical = scenarios["historical"][context]["mean_ms"] if name != "historical" else ms
                        by_context[context] = dict(count=detail, mean_ms=ms, delta_ms=ms - historical)
                    scenarios[variant] = by_context
            histories[policy] = dict(layer_counts=buckets, scenarios=scenarios)
        layouts[layout] = dict(placement=placement, histories=histories)
    return dict(tokens=len(steady), full_head_count=head, historical_head_count=historical_head,
                cold_chain_count=cold, hot_prefix_count=hot, generic_hot_prefix_count=proxy,
                layouts=layouts, limitations=[
                    "Whole expert walls include their PI, gate, local winners and any nested preload.",
                    "Measured head includes marked prep, kernel, activation and merge once. Unmarked setup gaps are excluded.",
                    "All-hot-only sensitivity replaces just four-hit layers. The serial-hot-prefix sensitivity assumes hot work runs before cold work using the .287 layout, with no credit for mixed overlap or changing route order.",
                    "Historical routed IDs determine only the miss counts. Synthetic expert windows and repeated head payloads are fixture service proxies.",
                    "CPU embedding gather, integrated layout and shared head/expert contention are unpriced.",
                ])


def target_budget(replay, four_chain, hot_chain):
    """Price the .315 target bounds on the same full USB static history."""
    def resident_terms(receipt):
        cases = [case for case in receipt["cases"] if case["arm"] == "resident"]
        return {key: mean(case[key] for case in cases) for key in
                ("consumer_count", "gate_count", "exposed_pi_count", "total_count", "kernel_count")}

    def compute(terms):
        return terms["consumer_count"] + terms["gate_count"] + terms["kernel_count"]

    def ms(count):
        return count * 1000 / TICK_HZ

    hot, cold = resident_terms(hot_chain), resident_terms(four_chain)
    expert_costs = dict(
        measured_all_hot_with_pi=hot["total_count"] + hot["kernel_count"],
        zero_sd_cold_exposed_pi_unchanged=compute(cold) + cold["exposed_pi_count"],
        all_hot_consumer_and_gate_only=compute(hot),
    )
    history = replay["layouts"]["full_usb"]["histories"]["static"]["scenarios"]["resident"]
    contexts = {}
    for context, row in history.items():
        parts = row["count"]
        # The original .313 report mislabeled final normalization as "router".
        final_norm_key = "final_norm" if "final_norm" in parts else "router"
        fixed = sum(parts[key] for key in ("fixed_body", "head", "embedding_pi", final_norm_key, "combine"))
        models = dict(current_full_usb_static=row["mean_ms"],
                      head_body_only=ms(parts["head"] + parts["fixed_body"]),
                      fixed_including_layer_combine=ms(fixed))
        models.update({name: ms(fixed + LAYERS * cost) for name, cost in expert_costs.items()})
        budgets = {
            target: dict(expert_budget_ms=target - ms(fixed),
                         expert_budget_per_layer_count=(target / 1000 * TICK_HZ - fixed) / LAYERS,
                         gap_ms={name: value - target for name, value in models.items()})
            for target in (1030, 1200)
        }
        contexts[context] = dict(models=models, head_ms=ms(parts["head"]), body_ms=ms(parts["fixed_body"]),
                                 other_fixed_ms=ms(fixed - parts["head"] - parts["fixed_body"]),
                                 budgets=budgets)
    return dict(tokens=replay["tokens"], routed_experts_per_layer=TOP, layers=LAYERS, all_hot=hot,
                four_cold=cold, expert_scenario_count=expert_costs, contexts=contexts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r"))
    for name in ("baseline_head", "full_head", "short_chain", "four_chain"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--hot-prefix", type=Path, help="optional matched .287 all-hot receipt")
    parser.add_argument("--target-budget", action="store_true",
                        help="append the .315 1030/1200 ms bounds; requires --hot-prefix")
    args = parser.parse_args()
    if args.target_budget and not args.hot_prefix:
        parser.error("--target-budget requires --hot-prefix")
    arms, _ = read_trace(args.trace)
    inputs = [json.loads(path.read_text()) for path in
              (args.baseline_head, args.full_head, args.short_chain, args.four_chain)]
    hot = json.loads(args.hot_prefix.read_text()) if args.hot_prefix else None
    report = compare(arms[8, "free"], *inputs, hot_chain=hot)
    if args.target_budget:
        report["target_budget"] = target_budget(report, inputs[-1], hot)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
