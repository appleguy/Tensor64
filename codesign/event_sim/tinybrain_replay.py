"""Replay saved FP32 TinyBrainBot routes with the target memory geometry.

The context sets the simulated KV budget and attention work per step. The
router selections come from the saved inference for all simulated geometries.
"""
import json
import os
from pathlib import Path

from .tinybrain_tick import geometry, holdout_routes

OBSERVED_STEPS = 395


def cases(context, head_bits, *, trace_path=None, policy="lru"):
    """Return one simulator input per recorded warm step, in prompt and token order.

    Set T64_TINYBRAIN_ROUTES or pass trace_path to read the original JSON in place.
    """
    if context not in (128, 384, 512) or head_bits not in (4, 8):
        raise ValueError("expected context 128, 384 or 512 and head bits 4 or 8")
    source = trace_path if trace_path is not None else os.environ.get("T64_TINYBRAIN_ROUTES")
    if not source:
        raise ValueError("set T64_TINYBRAIN_ROUTES to the recorded route JSON")
    with Path(source).open(encoding="utf-8") as stream:
        recorded = json.load(stream)["records"]
    return classify_cases(recorded, context, head_bits, policy=policy)


def classify_cases(recorded, context, head_bits, *, policy="lru"):
    """Classify the records from the original trace, including prompt warmup."""
    inputs = [{"id": row["id"], "prompt_tokens": row["prompt_tokens"],
               "generated_tokens": row["generated_tokens"], "routes": row["top4"]}
              for row in recorded]
    layout = geometry(context, head_bits)
    output = []
    slots = layout["rdram_cache_expert_bundles"]
    for _, first, (routes,) in holdout_routes(inputs, layout["cart_expert_bundles"], (slots,), policy=policy):
        output.extend(routes[first:])
    if len(output) != OBSERVED_STEPS:
        raise ValueError(f"expected {OBSERVED_STEPS} observed steps, found {len(output)}")
    return output


def distribution(recorded, context, head_bits, mode, *, policy="lru"):
    """Simulate every observed prediction. Use nearest-rank percentiles."""
    from math import ceil
    from .tinybrain_tick import EXPERT_BYTES, SD_BYTES, MIB, simulate

    inputs = classify_cases(recorded, context, head_bits, policy=policy)
    layout = geometry(context, head_bits)
    samples = []
    for index, sources in enumerate(inputs):
        result = simulate(context, head_bits, sources, mode)
        samples.append((result["elapsed_ms"], index, result))
    samples.sort(key=lambda x: x[:2])
    size = len(samples)
    median = samples[size // 2]
    tail = samples[ceil(0.95 * size) - 1]
    result = {
        "model": "tiny", "policy": policy, "context": context, "head_bits": head_bits, "mode": mode,
        "evidence": "SIM-UNVALIDATED", "route_run": "01bb612d36b5461380cf66ad99748222",
        "count": size, "p50_index": median[1], "p95_index": tail[1],
        "ms": median[0], "p95_ms": tail[0], "max_ms": samples[-1][0],
        "at_target": sum(x[0] <= 1200 for x in samples),
        "resource_ms": median[2]["resource_ms"],
        "pi_bytes": median[2]["traffic"]["pi_bytes"],
        "sd_bytes": median[2]["traffic"].get("sd_sector_bytes", 0),
        "cart_bytes": (layout["resident_matrix_bytes"] + MIB + 2 * SD_BYTES
                       + layout["cart_expert_bundles"] * EXPERT_BYTES),
        "rdram_bytes": (layout["rdram_without_expert_cache_bytes"]
                        + layout["rdram_cache_expert_bundles"] * EXPERT_BYTES),
        "memory": layout,
        "ordered_ms": [round(s[0], 5) for s in sorted(samples, key=lambda item: item[1])],
    }
    return result


if __name__ == "__main__":
    import argparse
    from .resource_dag import chrome_trace
    from .tinybrain_tick import TICK_HZ, simulate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=Path, help="Original router.json, or - for standard input")
    parser.add_argument("--trace-index", type=int)
    parser.add_argument("--policy", choices=("lru", "pin"), default="lru")
    parser.add_argument("--context", type=int, choices=[128, 384, 512], default=384)
    parser.add_argument("--head", type=int, choices=[4, 8], default=8)
    parser.add_argument("--mode", choices=["isolated_serial", "concurrent"], default="isolated_serial")
    args = parser.parse_args()
    import sys
    source = sys.stdin if str(args.routes) == "-" else args.routes.open()
    with source:
        rows = json.load(source)["records"]
    if args.trace_index is not None:
        requests = classify_cases(rows, args.context, args.head, policy=args.policy)
        _, plan = simulate(args.context, args.head, requests[args.trace_index], args.mode, return_schedule=True)
        print(json.dumps(chrome_trace(plan, TICK_HZ, "TinyBrainBot recorded step")))
    else:
        print(json.dumps([distribution(rows, c, b, m, policy=args.policy) for c in (128, 384, 512)
                          for b in (8, 4) for m in ("isolated_serial", "concurrent")]))
