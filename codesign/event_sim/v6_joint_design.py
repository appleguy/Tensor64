"""Quality-changing v6 c128 sensitivities, distinct from a deployment forecast.

Run as python3 -m codesign.event_sim.v6_joint_design EVIDENCE_ROOT.
"""

import argparse
from itertools import product
import json
from math import ceil, isfinite
from pathlib import Path

from .tinybrain_v6 import LAYERS, TOP, WIDTH
from .v6_rate_frontier import PI_MB_S, TARGETS, calculate, frontier
from .v6_schedule import PAGE, SECTOR

HEAD_ROWS = 32_000
EXP_WEIGHT_COUNT = 3 * WIDTH * 512
CPU_MHZ = 93.75
METADATA_LAUNCH_MS = .002
SD_MB_S = 10.3
OPTIMISTIC_SD_MB_S = 16
GRID = tuple(product((4, 3, 2, 1.5, 1), (32_000, 16_000, 8192, 4096), (8, 6, 4)))


def miss_envelope(histogram, tokens, retained):
    """Extrema over subsets of the original four, assuming unchanged pin identities.

    Fractional k is an independent mix of the adjacent integer policies, with
    the same mixture at every miss count. A confidence-correlated k needs a trace.
    """
    if (not 1 <= retained <= TOP or len(histogram) != TOP + 1
            or sum(histogram) != tokens * LAYERS or tokens <= 0
            or any(n < 0 for n in histogram)):
        raise ValueError("expected a complete full-USB miss histogram and 1 <= k <= 4")
    high_k = ceil(retained)
    low_k = int(retained)
    high_fraction = retained - low_k

    def bounds(k):
        return tuple(sum(n * fn(m) for m, n in enumerate(histogram)) / tokens for fn in
                     (lambda m: max(0, k + m - TOP), lambda m: min(k, m)))

    return tuple(lo + high_fraction * (hi-lo)
                 for lo, hi in zip(bounds(low_k), bounds(high_k), strict=True))


def encode_bundle(bits):
    """Q8_0 or hypothetical block32 with one fp16 scale and 256 B metadata."""
    if bits not in (8, 6, 4):
        raise ValueError("expected Q8, Q6 or Q4")
    metadata = 0 if bits == 8 else 256
    pi_bytes = EXP_WEIGHT_COUNT // 32 * (4 * bits + 2) + metadata
    return pi_bytes, ceil(pi_bytes / SECTOR) * SECTOR


def sd_price(demand_bytes, sd_mb_s, body_ms, expert_ms, tail_ms, target_ms, *,
             prefetch_bytes=0, useful_fraction=0):
    """Relaxed byte/service bound with a serial dependent head tail.

    Prefetch can move confirmed demand bytes earlier. Wasted prefetch consumes
    service. Useful prefetch is capped by the full pre-router body allowance.
    """
    rate = 1000 * sd_mb_s
    useful = min(demand_bytes, prefetch_bytes, rate * body_ms) * useful_fraction
    total = demand_bytes + prefetch_bytes - useful
    body_budget = target_ms - tail_ms
    routed_budget = body_budget - body_ms
    raw_budget = max(0, body_budget * rate)
    route_budget = max(0, routed_budget * rate)
    return dict(bytes=total, early_useful_bytes=useful, early_waste_bytes=prefetch_bytes-useful,
                raw_budget_bytes=raw_budget, post_router_budget_bytes=route_budget,
                bound_ms=tail_ms + max(body_ms + expert_ms, total / rate,
                                       body_ms + (demand_bytes-useful) / rate),
                required_no_prefetch_mb_s=(demand_bytes / (1000 * routed_budget)
                                           if routed_budget > 0 else None),
                required_perfect_prefetch_mb_s=(demand_bytes / (1000 * body_budget)
                                                if body_budget > 0 else None),
                needed_early_useful_bytes=max(0, demand_bytes-route_budget),
                max_waste_at_target_bytes=raw_budget-demand_bytes)


def price_design(baseline, histogram, retained, rows, bits, *, pi_mb_s=PI_MB_S,
                 early_pages=2, useful_fraction=.7):
    if not 128 <= rows <= HEAD_ROWS or rows % 128:
        raise ValueError("expected complete 128-row head bands")
    if early_pages < 0 or not 0 <= useful_fraction <= 1:
        raise ValueError("expected nonnegative prefetch pages and useful fraction in [0,1]")
    if not isfinite(pi_mb_s) or pi_mb_s <= 0:
        raise ValueError("expected a finite positive PI throughput")

    context = baseline["contexts"]["128"]
    active = retained * LAYERS
    share = retained / TOP
    bundle_pi, bundle_sd = encode_bundle(bits)
    if bundle_pi * LAYERS * TOP != baseline["expert"]["pi_bytes"] and bits == 8:
        raise ValueError("Q8 geometry differs from the resident fixture")
    best_misses, worst_misses = miss_envelope(histogram, baseline["tokens"], retained)

    # Keep all existing router work. Reserve 0.1 ms/layer for adaptive scores,
    # plus two fp32 scores per expert (24 per layer), read once per token.
    selection = 0.1 * LAYERS if retained < TOP else 0
    selection_bytes = LAYERS * 24 * 8 if retained < TOP else 0
    body = context["body"]["zero_pi_ms"] + selection + bool(selection_bytes) * METADATA_LAUNCH_MS
    # Pack selected head rows contiguously, preserve the whole input vocabulary.
    # Stream the output row map and headers, and allow one input-map fetch.
    map_bytes = 2 * rows + 16 * (rows // 128) + SECTOR if rows < HEAD_ROWS else 0
    shortlist_ms = 2 + 8 * rows / (1000 * CPU_MHZ) + 2 * METADATA_LAUNCH_MS if map_bytes else 0
    head = (baseline["head"]["consumer_ms"] * rows / HEAD_ROWS
            + baseline["head"]["setup_merge_ms"] + shortlist_ms + context["final_norm_ms"])
    # 4 ns/weight is a fused RSP allowance. Also price a staged 2-cycle/code CPU
    # path separately. Neither rate has been demonstrated on this workload.
    weights = EXP_WEIGHT_COUNT * active
    fused_ms = weights * 4e-6 if bits < 8 else 0
    staged_ms = weights * 2 / (1000 * CPU_MHZ) if bits < 8 else 0
    # The staged path adds RDRAM writes. The consumer reads the expanded
    # weights as it already does in the baseline.
    staged_write_bytes = weights * 34 / 32 if bits < 8 else 0
    consumer = baseline["expert"]["consumer_ms"] * share
    expert_fixed = (baseline["expert"]["gate_ms"] * share
                    + baseline["expert"]["selector_ms"] + context["combine_ms"]
                    + (active * METADATA_LAUNCH_MS if bits < 8 else 0))
    expert = consumer + expert_fixed + fused_ms
    pi_bytes = (context["body"]["pi_bytes"] + context["embedding_pi_bytes"] + active * bundle_pi
                + baseline["head"]["pi_bytes"] * rows // HEAD_ROWS + selection_bytes + map_bytes)
    cold_best, cold_worst = best_misses * bundle_sd, worst_misses * bundle_sd

    targets = {}
    for target in TARGETS:
        rates = frontier(consumer, body + expert_fixed + fused_ms + head, pi_bytes, pi_mb_s, target)
        staged = frontier(consumer, body + expert_fixed + staged_ms + head, pi_bytes, pi_mb_s, target)
        target_rows = dict(ideal_all_hot_ms=rates["bound_ms"], pi_required_mb_s=rates["required_pi_mb_s"],
                           expert_speed_required=rates["required_compute_speed"],
                           expert_mmac_s_required=(weights / (1e6 * consumer / 1000)
                                                  * rates["required_compute_speed"]
                                                  if rates["required_compute_speed"] is not None else None),
                           staged_ideal_ms=staged["bound_ms"],
                           staged_expert_speed_required=staged["required_compute_speed"],
                           zero_unpack_slack_ms=target-body-expert_fixed-consumer-head)
        for rate in (SD_MB_S, OPTIMISTIC_SD_MB_S):
            def cold(demand, **kwargs):
                result = sd_price(demand, rate, body, expert, head, target, **kwargs)
                result["bound_ms"] = max(result["bound_ms"], rates["pi_service_ms"])
                return result

            min_demand = cold(cold_best)
            max_demand = cold(cold_worst)
            early = cold(cold_worst, prefetch_bytes=early_pages * PAGE * SECTOR * LAYERS,
                         useful_fraction=useful_fraction)
            # Ideal early SD: all consumed bytes, all pre-router capacity reusable.
            ideal = max(head + max(body + expert, cold_best / (1000 * rate)),
                        rates["pi_service_ms"])
            target_rows[str(rate)] = dict(best_cold=min_demand, worst_cold=max_demand,
                                          worst_with_prefetch=early, ideal_early_ms=ideal)
        targets[target] = target_rows
    return dict(k=retained, rows=rows, expert_bits=bits, body_ms=body, head_ms=head,
                expert_consumer_ms=consumer, expert_fixed_ms=expert_fixed, fused_decode_ms=fused_ms,
                staged_decode_ms=staged_ms, staged_rdram_write_bytes=staged_write_bytes,
                selection_ms=selection, shortlist_ms=shortlist_ms, pi_bytes=pi_bytes,
                metadata_pi_bytes=dict(router=selection_bytes, head=map_bytes,
                                       expert=active * (256 if bits < 8 else 0)),
                sd_best_bytes=cold_best, sd_worst_bytes=cold_worst,
                all_cold_bytes=active*bundle_sd, targets=targets)


def pareto(rows, target, metric):
    """Preserve as many expert uses, output rows and expert bits as possible."""
    feasible = [(r["k"], r["rows"], r["expert_bits"]) for r in rows if metric(r["targets"][target]) <= target]
    return [a for a in feasible if not any(b != a and all(x >= y for x, y in zip(b, a))
                                          for b in feasible)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("--pi-mb-s", type=float, default=PI_MB_S)
    parser.add_argument("--early-pages", type=int, default=2, help="issued pages per layer")
    parser.add_argument("--useful-fraction", type=float, default=.7)
    args = parser.parse_args()

    names = (
        "resident-history-integration/replay.json", "resident-history-target-gap/score.json",
        "pi-full-resident-measured/comparison.json", "chain-all-hot-measured/comparison.json",
        "chain-resident-measured/comparison.json", "console-cycle-20261227/search/depth/search.json",
    )
    inputs = [json.loads((args.evidence_root / name).read_text()) for name in names]
    baseline = calculate(*inputs, pi_mb_s=args.pi_mb_s)
    static = inputs[0]["layouts"]["full_usb"]
    histogram = static["histories"]["static"]["layer_counts"]
    rows = [price_design(baseline, histogram, *choice, pi_mb_s=args.pi_mb_s,
                         early_pages=args.early_pages, useful_fraction=args.useful_fraction)
            for choice in GRID]
    margins = {target: dict(
        all_hot=pareto(rows, target, lambda x: x["ideal_all_hot_ms"]),
        **{str(rate): dict(
            ideal_early=pareto(rows, target, lambda x: x[str(rate)]["ideal_early_ms"]),
            worst_cold=pareto(rows, target, lambda x: x[str(rate)]["worst_cold"]["bound_ms"]),
            worst_with_prefetch=pareto(rows, target, lambda x: x[str(rate)]["worst_with_prefetch"]["bound_ms"]),
        ) for rate in (SD_MB_S, OPTIMISTIC_SD_MB_S)},
    ) for target in TARGETS}
    report = dict(tokens=baseline["tokens"], full_usb_static_miss_counts=histogram,
                  full_usb_hot_slots=static["placement"]["hot_slots"], pi_mb_s=args.pi_mb_s,
                  early_pages=args.early_pages, useful_fraction=args.useful_fraction,
                  depth_reference=baseline["depth"], pareto=margins, rows=rows)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
