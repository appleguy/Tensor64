"""Opt-in routed history projection using whole measured one-slot gated service."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean

from .image_c_sd_gate import HYBRID_SECTORS, replay
from .tinybrain_v6 import (
    TICK_HZ, TOP, W8_MMAC_S, dense_cart_placement, dense_embedding_pi,
    dense_head_period, experts, fixed_body, policies,
)
from .v6_trace import read_trace

BITS = (8, 8, 8)
COMBINE_COUNT = ceil(480 * TICK_HZ / 1e6)


def measured_cases(payload):
    """Check the two gated ABBA repeats and their single-slot geometry."""
    if (payload.get("mode") != "image_c" or payload.get("timing_usable") is not True
            or tuple(payload["sectors_per_descriptor"]) != HYBRID_SECTORS
            or [r["offset"] for r in payload["files"]] != [2448, 4896]
            or [r["arm"] for r in payload["cases"]] != ["base", "gated", "gated", "base"]):
        raise ValueError("expected verified .144 same-window ABBA comparison")
    cases = [r for r in payload["cases"] if r["arm"] == "gated"]
    for case in cases:
        if (case["policy"] != "single" or [p["jobs"] for p in case["publications"]] != [11, 6, 5]
                or [r["after"] for r in case["gate_spans"]] != [15, 43]
                or len(case["observed_ticks"]) != 22 or len(case["transfers"]) != 74
                or len(case["consumer_spans"]) != 56
                or case["a_end"] != case["consumer_spans"][27]["end"]
                or case["total_count"] != case["consumer_spans"][-1]["end"]):
            raise ValueError("expected two completed gated experts and one cold staging slot")
    return cases


def layer_prices(hot_prefix, one_cold_count, paired_count):
    """Replace each cold region with an inclusive wall; combine the layer once."""
    return [hot_prefix[misses] + (misses // 2) * paired_count
            + (misses % 2) * one_cold_count + COMBINE_COUNT
            for misses in range(TOP + 1)]


def reverse_file_order(receipt, trace):
    """Swap source-conditioned CPU service, with optional raw-progress motion."""
    raw = [case["trace"]["jobs"] for case in trace["cases"] if "trace" in case]
    same_windows = [(r["offset"], r["lba"]) for r in trace["files"]] == [
        (r["offset"], r["lba"]) for r in receipt["files"]]
    if (trace.get("trace_usable") is not True or len(raw) != 4 or not same_windows
            or any(len(jobs) != 22 for jobs in raw)):
        raise ValueError("expected matching two-window Type 5 controls")
    close = [mean(mean(jobs[i]["endpoint_count"]) for jobs in raw) for i in range(22)]
    shift = [round((close[11+i] - close[11]) - (close[i] - close[0])) for i in range(11)]
    shifts = shift + [shift[-1] - t for t in shift]
    result = []
    for case in measured_cases(receipt):
        gate_a, gate_b = (r["count"] for r in case["gate_spans"])
        forward = replay(case, gate_a, second_gate_count=gate_b)
        spans = case["consumer_spans"]
        reversed_spans = [dict(r, count=spans[(i + 28) % 56]["count"]) for i, r in enumerate(spans)]
        scenarios = {}
        for name, consumers, motion in (
                ("down_and_gate_only", [r if r["role"] == "down" else spans[i]
                                        for i, r in enumerate(reversed_spans)], [0] * 22),
                ("all_consumers_fixed_release", reversed_spans, [0] * 22),
                ("all_consumers_raw_progress_sensitivity", reversed_spans, shifts)):
            changed = [t + delta for t, delta in zip(case["observed_ticks"], motion, strict=True)]
            if changed != sorted(changed):
                raise ValueError("release sensitivity reversed descriptor order")
            reverse = replay(dict(case, consumer_spans=consumers, observed_ticks=changed),
                             gate_b, second_gate_count=gate_a)
            scenarios[name] = dict(
                wall_delta=reverse["wall"] - forward["wall"],
                last_head_delta=reverse["heads"][-1] - forward["heads"][-1],
                added_prefixes=sorted(set(reverse["prefixes"]) - set(forward["prefixes"])),
                lost_prefixes=sorted(set(forward["prefixes"]) - set(reverse["prefixes"])),
                anchored_reverse_wall=case["total_count"] + reverse["wall"] - forward["wall"])
        result.append(dict(case=case["case"], measured_forward_wall=case["total_count"],
                           forward_model_wall=forward["wall"], scenarios=scenarios))
    return dict(cases=result, descriptor_raw_progress_shifts_count=shifts)


def compare(control, receipt, head_receipt, merge_count):
    if merge_count < 0:
        raise ValueError("expected nonnegative whole-head merge service")
    cases = measured_cases(receipt)
    head = dense_head_period(head_receipt)
    single = mean(case["a_end"] for case in cases)
    pair = mean(case["total_count"] for case in cases)
    # Without a transport receipt the existing cold fetch can overlap hot work.
    # Use the pure hot DAG prefix from a schedule with only hot expert tasks.
    hot = experts(BITS, 1, "image_c", W8_MMAC_S, 0)
    hot_prefix = [hot.span(f"bundle{TOP-m-1}.down.704.dot").end if m < TOP else 0
                  for m in range(TOP + 1)]
    pair_prices = layer_prices(hot_prefix, single, pair)
    single_prices = layer_prices(hot_prefix, single, 2 * single)
    if pair_prices[0] != hot.makespan_ticks:
        raise ValueError("hot prefix and retained combine must reconstruct the all-hot layer")
    sequences = {name: [step.layers for step in seq[1:]] for name, seq in control.items()}
    tokens = sum(map(len, sequences.values()))
    if not tokens:
        raise ValueError("expected steady routed decode steps")
    layouts = {}
    for name, bounded in (("full_usb", False), ("bounded_usb", True)):
        placement = dense_cart_placement(bounded_usb=bounded)
        embedding = mean(dense_embedding_pi(step.input_id, placement["head"][0])
                         for seq in control.values() for step in seq[1:])
        fixed = {context: fixed_body(context, "image_c", W8_MMAC_S) + ceil(160 * TICK_HZ / 1e6)
                 + embedding + mean(head["projected_wall_count"]["checkpoint"])
                 + head["prep_count"] + merge_count for context in (128, 384)}
        histories = {"static": [], "lru": []}
        for _, _, scores, _ in policies(sequences, (placement["hot_slots"],), False):
            for policy, rows in scores.items():
                histories[policy].extend(rows)
        result = {}
        for policy, rows in histories.items():
            counts = [sum(row.count(miss) for row in rows) for miss in range(TOP + 1)]
            pair_layer = sum(n * cost for n, cost in zip(counts, pair_prices, strict=True)) / tokens
            single_layer = sum(n * cost for n, cost in zip(counts, single_prices, strict=True)) / tokens
            result[policy] = dict(
                layer_counts=counts, mean_misses=sum(n*m for m, n in enumerate(counts))/tokens,
                mean_pairs=sum(n*(m//2) for m, n in enumerate(counts))/tokens,
                mean_odd_cold=sum(n for m, n in enumerate(counts) if m % 2)/tokens,
                mean_token_ms={c: dict(paired=(t+pair_layer)*1000/TICK_HZ,
                                       independent=(t+single_layer)*1000/TICK_HZ)
                               for c, t in fixed.items()})
        layouts[name] = dict(placement=placement, embedding_count=embedding, histories=result)
    return dict(tokens=tokens, gate_pair_wall_count=pair, odd_first_prefix_proxy_count=single,
                extra_b_publication_in_odd_proxy_count=mean(sum(r["count"] for r in c["publications"][1:])
                                                           for c in cases),
                pair_credit_vs_two_first_prefix_proxies_count=2*single-pair,
                measured=[dict(case=r["case"], first_consume=r["a_end"], wall=r["total_count"])
                          for r in cases], combine_count=COMBINE_COUNT,
                layer_count_by_misses=dict(paired=pair_prices, independent=single_prices),
                merge_count=merge_count, layouts=layouts,
                limitations=[
                    "One cold price is A through final consume while B was active, not isolated one-expert latency.",
                    "Cold pair walls already include HEAD, PI, gate/up/down, local winners and CPU prep; no duplicate charges.",
                    "Pairs repeat only at same-layer disjoint cold pairs, after hot work and before any odd cold proxy.",
                    "No inter-pair pipeline or reuse across layers; model assumes eligible pairs behave like the fixture.",
                    "Hot expert, body, embedding and 250-band head costs are existing v6 projections."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r"))
    parser.add_argument("gated", type=Path)
    parser.add_argument("head_period", type=Path)
    parser.add_argument("--global-merge-count", type=int, required=True)
    parser.add_argument("--order-trace", type=Path, help="matched .143 Type 5 source sensitivity")
    args = parser.parse_args()
    arms, _ = read_trace(args.trace)
    gated = json.loads(args.gated.read_text())
    result = compare(arms[8, "free"], gated,
                     json.loads(args.head_period.read_text()), args.global_merge_count)
    if args.order_trace:
        result["reverse_file_order"] = reverse_file_order(gated, json.loads(args.order_trace.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
