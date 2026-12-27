"""Price P1c value requests after removing actual cache hits.

Use the same held-out prompts and frozen layout selection as pkm_locality.
Only the legacy cost proxy is applied. No device or inference execution.

Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-half-086.318
"""
import argparse
import io
import json
import sys
from collections import Counter

import numpy as np

from .pkm_locality import (CAPACITIES, COMMAND, DISTANCE, EXTRA, SECTOR_BYTES, SITES,
                           accesses, addresses, fit, read_trace)


def frequent_rows(fit_ids):
    """Rank natural IDs by number of lookup batches needing each value."""
    counts = Counter()
    for batch in fit_ids.reshape(-1, np.prod(fit_ids.shape[3:])):
        counts.update(set(batch.tolist()))
    return sorted(counts, key=lambda row: (-counts[row], row))


def cost(misses, hits, sector):
    """Rebuild spans from the distinct misses. Count demand hits inside them."""
    positions = sorted(sector[row] for row in misses)
    if not positions:
        return 0, 0, 0, 0.0
    commands, sectors = 1, 1
    for a, b in zip(positions, positions[1:]):
        if b - a > DISTANCE:
            commands += 1
            sectors += 1
        else:
            sectors += b - a
    crossed = 0
    if hits:
        # A hit is transferred again if its two nearest missed neighbors join.
        requested = sorted(sector[row] for row in hits)
        j = 0
        for row in requested:
            while j < len(positions) and positions[j] < row:
                j += 1
            if 0 < j < len(positions) and positions[j] - positions[j-1] <= DISTANCE:
                crossed += 1
    return commands, sectors, crossed, commands * COMMAND + (sectors - commands) * EXTRA


def evaluate(ids, sector, capacity, policy, ranked):
    """Per-token costs, with both sites separate and no cross-prompt history."""
    static = set(ranked[:capacity]) if policy == "static" else None
    counts = np.zeros((len(ids), ids.shape[1], len(SITES), 6))
    for i, seq in enumerate(ids):
        for t, j, misses, hits, _ in accesses(seq, capacity, policy == "split", static):
            counts[i, t, j] = len(misses), len(hits), *cost(misses, hits, sector)
    fields = ("misses", "hits", "commands", "sectors", "crossed_hits", "proxy_ms")
    by_token = counts.sum(2)
    summary = dict(zip(fields, by_token.mean((0, 1)).tolist(), strict=True))
    summary["hit_fraction"] = summary["hits"] / (summary["misses"] + summary["hits"])
    summary["bytes"] = summary["sectors"] * SECTOR_BYTES
    summary["sites"] = {str(site): dict(zip(fields, counts[:, :, j].mean((0, 1)).tolist(), strict=True))
                        for j, site in enumerate(SITES)}
    if static is not None:
        jobs, sectors, _, price = cost(static, set(), sector)
        summary["fill"] = dict(rows=len(static), commands=jobs, sectors=sectors, proxy_ms=price)
    return summary, by_token[:, :, -1].mean(1)


def analyze(ids, prompts, n=512, capacities=CAPACITIES):
    build = prompts % 2 == 0
    trained = ids[build]
    test = ids[~build]
    layouts, _, selected = fit(trained, n)
    ranked = frequent_rows(trained)
    results, metrics = {}, {"held_out_tokens": test.shape[0] * test.shape[1]}
    for label in dict.fromkeys(("identity", selected)):
        sector = addresses(np.arange(n * n), layouts[label]).tolist()
        baseline, cold = evaluate(test, sector, 0, "shared", ranked)
        result = results[label] = {"uncached": baseline}
        metrics[label + "_base_proxy_ms"] = baseline["proxy_ms"]
        for policy in ("shared", "split", "static"):
            curve = result[policy] = {}
            for rows in capacities:
                entry, price = evaluate(test, sector, rows, policy, ranked)
                saved = cold - price
                entry.update(mean_saved_ms=float(saved.mean()), min_saved_ms=float(saved.min()),
                             max_saved_ms=float(saved.max()), improved=int(np.sum(saved > 1e-9)),
                             prompts=list(map(int, prompts[~build])), saved_by_prompt_ms=saved.tolist())
                if policy == "static":
                    entry["net_saved_one_fill_per_prompt_ms"] = float(saved.mean() -
                                                                      entry["fill"]["proxy_ms"] / test.shape[1])
                curve[str(rows)] = entry
                for key in ("mean_saved_ms", "hit_fraction", "commands", "sectors", "crossed_hits"):
                    metrics[f"{label}_{policy}_{rows}_{key}"] = entry[key]
    return dict(metrics=metrics, selected=selected, placements=results,
                proxy=dict(command_ms=COMMAND, increment_ms=EXTRA, distance=DISTANCE,
                           sector_bytes=SECTOR_BYTES, measured=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="P1c decode NPZ, or - for stdin")
    args = parser.parse_args()
    stream = io.BytesIO(sys.stdin.buffer.read()) if args.trace == "-" else args.trace
    print(json.dumps(analyze(*read_trace(stream)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
