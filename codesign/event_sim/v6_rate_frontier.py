"""Price optimistic v6 latency bounds from accepted resident and depth receipts.

Run as python3 -m codesign.event_sim.v6_rate_frontier EVIDENCE_ROOT.
The PI volume bound is conditional on that volume crossing PI each token.
The consumer bound keeps the selected implementation's service proxies.
"""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

from .image_c_sd_resident_history import hot_chain_cases, resident_head, target_budget
from .resource_dag import Task, analyze_dependencies
from .tinybrain_v6 import LAYERS, LINKS, TOP, TICK_HZ, W8_MMAC_S, WIDTH, body_plan
from .v6_schedule import K144, PAGE

TARGETS = (1200, 1030)
PI_MB_S = LINKS["image_c"][0]
EMBEDDING_BYTES = 6144 + 384  # dense_embedding_pi's two ranges


def ms(count):
    return count * 1000 / TICK_HZ


def frontier(compute_ms, serial_ms, pi_bytes, pi_mb_s, target_ms, *,
             compute_speed=1, pi_speed=1, bytes_kept=1):
    """Independent work and transfer rates, with perfect overlap between them.

    serial_ms is causal work on the compute path outside compute_speed.
    bytes_kept discounts only PI traffic, with free decoding and no compute credit.
    """
    positive = (pi_mb_s, target_ms, compute_speed, pi_speed)
    nonnegative = (compute_ms, serial_ms, pi_bytes, bytes_kept)
    if (any(not isfinite(x) or x <= 0 for x in positive)
            or any(not isfinite(x) or x < 0 for x in nonnegative) or bytes_kept > 1):
        raise ValueError("expected finite positive rates and a retained byte fraction in [0,1]")
    adjusted_bytes = pi_bytes * bytes_kept
    compute_path = serial_ms + compute_ms / compute_speed
    pi_path = adjusted_bytes / (1000 * pi_mb_s * pi_speed)
    compute_budget = target_ms - serial_ms
    required_compute = None
    if compute_budget > 0:
        required_compute = compute_ms / compute_budget
    elif compute_budget == 0 and compute_ms == 0:
        required_compute = 0
    return dict(bound_ms=max(compute_path, pi_path), compute_path_ms=compute_path,
                pi_service_ms=pi_path,
                required_compute_speed=required_compute,
                required_pi_mb_s=adjusted_bytes / (1000 * target_ms),
                max_fraction_of_original_bytes=(1000 * target_ms * pi_mb_s * pi_speed / pi_bytes
                                                if pi_bytes else None))


def body_resources(context):
    body = body_plan(context, "image_c", W8_MMAC_S)
    # Keep the body dependencies, give every PI operation zero service.
    tasks = [Task(s.name, 0 if "pi" in s.resources else s.end - s.start,
                  s.resources, s.dependencies) for s in body.spans]
    _, ends = analyze_dependencies(tasks, body.capacity)
    busy = {k: ms(body.resource_busy_ticks[k] * LAYERS) for k in ("pi", "cpu", "rsp")}
    # The streamed body matrices are qkv (1280 rows) and out (768 rows).
    size = LAYERS * (1280 + WIDTH) * WIDTH * 34 // 32
    return dict(pi_bytes=size, wall_ms=ms(body.makespan_ticks * LAYERS),
                zero_pi_ms=ms(max(ends.values()) * LAYERS), resource_service_ms=busy)


def equal_payload(volumes):
    if not volumes or len(set(volumes)) != 1:
        raise ValueError("expected equal PI payloads in matched fixtures")
    return volumes[0]


def depth_endpoints(depth):
    """Read the paired search endpoints and price SD traffic separately."""
    tokens = depth["metrics"]["steps"]
    short_jobs = tokens * LAYERS * TOP
    result = {}
    for policy, rows in depth["results"].items():
        depth4 = rows["timing"]["4"]
        jobs = equal_payload([r["posted"] for r in depth4.values()])
        # Every rank retains one K144 short job. All other jobs are 256 sectors.
        sd_bytes = (jobs * PAGE - short_jobs * (PAGE - K144[0])) * 512 / tokens
        result[policy] = dict(
            depth_two_ms={k: r["wall"]["mean"] for k, r in rows["timing"]["2"].items()},
            depth_four_ms={k: r["wall"]["mean"] for k, r in depth4.items()},
            oracle_four_ms={k: r["wall"]["mean"] for k, r in rows["timing"]["oracle4"].items()},
            sd_jobs=jobs, sd_bytes_per_token=sd_bytes,
            exposed_overhead_ms={k: r["fee_ms"] for k, r in depth4.items()},
            required_sd_mb_s={t: sd_bytes / (1000 * t) for t in TARGETS},
        )
    return result


def calculate(replay, accepted_gap, head, hot, cold, depth, *,
              pi_mb_s=PI_MB_S, compute_speed=1, pi_speed=1, bytes_kept=1):
    rebuilt = target_budget(replay, cold, hot)
    if rebuilt["tokens"] != depth["metrics"]["steps"]:
        raise ValueError("expected matched history lengths")
    for ctx, row in rebuilt["contexts"].items():
        expected = accepted_gap["contexts"][ctx]["models"]
        if any(not isclose(value, expected[name], abs_tol=1e-6)
               for name, value in row["models"].items()):
            raise ValueError("reconstructed .315 endpoints differ from the accepted score")

    hot_chain_cases(hot)
    head_cost = resident_head(head)["adjusted"]
    head_passes = [c for c in head["cases"] if c["mode"] == "adjusted"]
    hot_passes = [c for c in hot["cases"] if c["arm"] == "resident"]
    head_bytes = equal_payload([sum(p["bytes"] for b in c["bands"] for p in b["parts"])
                                for c in head_passes])
    expert_bytes = equal_payload([sum(x["bytes"] for x in c["transfers"])
                                  for c in hot_passes]) * LAYERS
    first_head = [c["bands"][0]["parts"][0] for c in head_passes]
    first_expert = [c["transfers"][0] for c in hot_passes]
    fill_rates = dict(
        head=[p["bytes"] / (1000 * ms(p["join_hi"] - p["len_lo"])) for p in first_head],
        expert=[p["bytes"] / (1000 * ms(p["end"] - p["start"])) for p in first_expert],
    )

    # Remove all explicitly nested PI probe handling from the consumer proxy.
    # The remaining spans still include SP/RDRAM work and may reflect PI contention.
    head_consumer = ms(head["adjusted"]["compute_without_probe"])
    head_setup = ms(sum(head_cost[k] for k in ("prep", "kernel", "activation", "merge", "merge_gap")))
    head_ms = ms(head_cost["total"])
    expert = {k: ms(v * LAYERS) for k, v in rebuilt["all_hot"].items()}
    residue = expert["total_count"] - sum(expert[k] for k in
                                         ("consumer_count", "gate_count", "exposed_pi_count"))
    result = dict(tokens=rebuilt["tokens"], pi_mb_s=pi_mb_s, first_fill_mb_s=fill_rates,
                  joint_inputs=dict(compute_speed=compute_speed, pi_speed=pi_speed,
                                    bytes_kept=bytes_kept),
                  head=dict(wall_ms=head_ms, pi_bytes=head_bytes, consumer_ms=head_consumer,
                            setup_merge_ms=head_setup, outside_proxy_ms=head_ms-head_consumer-head_setup),
                  expert=dict(pi_bytes=expert_bytes, consumer_ms=expert["consumer_count"],
                              gate_ms=expert["gate_count"], selector_ms=expert["kernel_count"],
                              exposed_pi_ms=expert["exposed_pi_count"], other_ms=residue,
                              wall_ms=expert["total_count"] + expert["kernel_count"]),
                  depth=depth_endpoints(depth), contexts={})
    history = replay["layouts"]["full_usb"]["histories"]["static"]["scenarios"]["resident"]
    for ctx, row in rebuilt["contexts"].items():
        parts = history[ctx]["count"]
        body = body_resources(int(ctx))
        if not isclose(body["wall_ms"], row["body_ms"], abs_tol=1e-6):
            raise ValueError("fixed body projection differs from .313")
        embedding = ms(parts["embedding_pi"])
        norm = ms(parts.get("final_norm", parts.get("router")))
        combine = ms(parts["combine"])
        traffic = head_bytes + expert_bytes + body["pi_bytes"] + EMBEDDING_BYTES
        compute = body["zero_pi_ms"] + head_consumer + expert["consumer_count"]
        serial = head_setup + expert["gate_count"] + expert["kernel_count"] + norm + combine
        scenarios = dict()
        for target in TARGETS:
            base = frontier(compute, serial, traffic, pi_mb_s, target)
            joint = frontier(compute, serial, traffic, pi_mb_s, target,
                             compute_speed=compute_speed, pi_speed=pi_speed, bytes_kept=bytes_kept)
            scenarios[target] = dict(
                baseline=base, joint=joint,
                head_expert_only_pi_required_mb_s=(head_bytes + expert_bytes) / (1000 * target),
                expert_only_consumer_fraction_to_remove=max(0, 1-target/expert["consumer_count"]),
                additive_fixed_budget_ms=target-row["models"]["fixed_including_layer_combine"],
            )
        result["contexts"][ctx] = dict(
            endpoints_ms=row["models"], body=body, embedding_pi_ms=embedding,
            embedding_pi_bytes=EMBEDDING_BYTES, final_norm_ms=norm, combine_ms=combine,
            pi_bytes=traffic, pi_service_ms={k: v / (1000 * pi_mb_s)
                for k, v in dict(head=head_bytes, experts=expert_bytes, body=body["pi_bytes"],
                                 embedding=EMBEDDING_BYTES).items()},
            perfect_memory_proxy_ms=compute + serial, scalable_compute_proxy_ms=compute,
            remaining_serial_proxy_ms=serial, targets=scenarios)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("--pi-mb-s", type=float, default=PI_MB_S)
    parser.add_argument("--compute-speed", type=float, default=1)
    parser.add_argument("--pi-speed", type=float, default=1)
    parser.add_argument("--bytes-kept", type=float, default=1)
    args = parser.parse_args()
    names = (
        "resident-history-integration/replay.json", "resident-history-target-gap/score.json",
        "pi-full-resident-measured/comparison.json", "chain-all-hot-measured/comparison.json",
        "chain-resident-measured/comparison.json", "console-cycle-20261227/search/depth/search.json",
    )
    inputs = [json.loads((args.evidence_root / name).read_text()) for name in names]
    report = calculate(*inputs, pi_mb_s=args.pi_mb_s, compute_speed=args.compute_speed,
                       pi_speed=args.pi_speed, bytes_kept=args.bytes_kept)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
