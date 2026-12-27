"""Compare P1c value layouts and cache reuse on disjoint prompts.

python3 -B -m codesign.event_sim.pkm_locality picks.npz
Pass - for a binary NPZ stream. Each token has two separate lookup batches.
Physical order changes only the value address. The model's ranked inputs and
multiplicities are preserved. Image C busy times are legacy proxy estimates.

Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-half-086.312
"""
import argparse
import io
import json
import sys
from collections import OrderedDict

import numpy as np

from sc64.n1 import pkmorder


SITES = (3, 7)
CAPACITIES = (64, 128, 256, 512, 1024)
COMMAND, EXTRA = pkmorder.CARD["C"]
DISTANCE = int(COMMAND / EXTRA)
SECTOR_BYTES = 512


def read_trace(stream):
    with np.load(stream, allow_pickle=False) as z:
        ids, prompts = z["ids"], z["prompt_id"]
        if (ids.shape != (32, 8, 2, 4, 32) or ids.dtype != np.uint32
                or not np.array_equal(prompts, np.arange(192, 224))
                or not np.array_equal(z["step"], np.arange(1, 9))
                or not np.array_equal(z["site"], SITES) or int(z["n"]) != 512
                or z["next_match"].shape != (32, 8) or not z["next_match"].all()
                or ids.max() >= 512 ** 2):
            raise ValueError("expected the matched P1c 32 by 8 decode trace")
        return ids.astype(np.int64), prompts


def addresses(ids, perm):
    """Map only the value fetches. Duplicate physical addresses can be read once."""
    n = len(perm)
    if not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError("second-key placement must be a bijection")
    physical = ids // n * n + perm[ids % n]
    restored = physical // n * n + np.argsort(perm)[physical % n]
    if not np.array_equal(ids, restored):
        raise ValueError("rank or row changed")
    return physical


def demand(physical, distance):
    """Per (prompt, step, site) accounting, no reuse across either axis."""
    ordered = np.sort(physical.reshape(*physical.shape[:3], -1), axis=-1)
    delta = np.diff(ordered, axis=-1)
    unique = 1 + (delta > 0).sum(-1)
    commands = 1 + (delta > distance).sum(-1)
    extra = np.where((delta > 1) & (delta <= distance), delta - 1, 0).sum(-1)
    moved = unique + extra
    return dict(unique=unique, commands=commands, sectors=moved,
                bytes=moved * SECTOR_BYTES,
                proxy_ms=COMMAND * commands + EXTRA * (moved - commands))


def summarize(values):
    return {label: {name: float(select(x).mean()) for name, x in values.items()}
            for label, select in (("site3", lambda x: x[:, :, 0]),
                                  ("site7", lambda x: x[:, :, 1]),
                                  ("token", lambda x: x.sum(-1)))}


def fit(ids, n):
    # Each site is a separate row, so no edge joins keys from different sites.
    matrix = pkmorder.cooccur(ids.reshape(-1, np.prod(ids.shape[3:])), n)
    layouts = {"identity": np.arange(n), "spectral": np.argsort(pkmorder.spectral(matrix)),
               "greedy": np.argsort(pkmorder.greedy(matrix))}
    scores = {label: summarize(demand(addresses(ids, perm), DISTANCE))
              for label, perm in layouts.items()}
    selected = min(scores, key=lambda label: scores[label]["token"]["proxy_ms"])
    return layouts, scores, selected


def compare(ids, layouts, prompts):
    results = {}
    baseline = demand(ids, DISTANCE)
    for name, perm in layouts.items():
        physical = addresses(ids, perm)
        placed = demand(physical, DISTANCE)
        change = {field: (placed[field] - old).sum(-1).mean(-1)
                  for field, old in baseline.items()}
        results[name] = {
            "adjacent": summarize(demand(physical, 1)),
            "legacy": summarize(placed),
            "change_per_prompt": [
                dict(prompt=int(p), **{field: float(d[i]) for field, d in change.items()})
                for i, p in enumerate(prompts)],
        }
    return results


def frequency(ids, n):
    """Count repeats without inferring the weights of either lookup."""
    rows = ids.reshape(*ids.shape[:3], -1)
    unique = 1 + (np.diff(np.sort(rows), axis=-1) > 0).sum(-1)
    head_unique = 1 + (np.diff(np.sort(ids), axis=-1) > 0).sum(-1)
    first = 1 + (np.diff(np.sort(rows // n), axis=-1) > 0).sum(-1)
    previous = np.zeros(len(SITES), dtype=int)
    cross_site = 0
    for sequence in rows:
        for t, token in enumerate(sequence):
            cross_site += len(set(token[0]) & set(token[1]))
            if t:
                for j, picks in enumerate(token):
                    previous[j] += len(set(picks) & set(sequence[t - 1][j]))
    return {
        "site_totals": {
            str(site): dict(
                within_head_duplicates=int((ids.shape[-1] - head_unique[:, :, j]).sum()),
                across_head_duplicates=int((head_unique[:, :, j].sum(-1) - unique[:, :, j]).sum()),
                previous_step_intersection=int(previous[j]),
                mean_distinct_first_keys=float(first[:, :, j].mean()))
            for j, site in enumerate(SITES)},
        "same_step_site_intersection": cross_site,
        "transitions_per_site": len(rows) * (rows.shape[1] - 1),
    }


def accesses(sequence, capacity, split=False, static=None):
    """Demand-only LRU. Take a snapshot for a whole site before any insertion.

    Each unique row touches once in first-occurrence order (head, then rank).
    Each invocation starts a new prompt. Unlimited capacity gives the upper
    bound for a cold prompt with no speculative fetches.
    """
    banks = [OrderedDict(), OrderedDict()] if split else [OrderedDict()]
    limit = capacity // len(banks) if capacity is not None else None
    for step, token in enumerate(sequence):
        for j, lookup in enumerate(token):
            rows = dict.fromkeys(lookup.ravel().tolist())
            if static is not None:
                yield step, j, rows.keys() - static, rows.keys() & static, 0
                continue
            cache = banks[j if split else 0]
            hits = rows.keys() & cache.keys()
            same = sum(cache[x] == step for x in hits)
            yield step, j, rows.keys() - hits, hits, same
            for x in rows:
                cache[x] = step
                cache.move_to_end(x)
                if limit is not None and len(cache) > limit:
                    cache.popitem(last=False)


def reuse(sequence, capacity, split=False):
    """Unique rows, prior-step hits and same-step earlier-site hits."""
    counts = np.zeros((len(sequence), 2, 3), dtype=int)
    for step, j, misses, hits, same in accesses(sequence, capacity, split):
        counts[step, j] = len(misses) + len(hits), len(hits) - same, same
    return counts


def cache_sweep(ids):
    curves = {}
    for split in (False, True):
        series = curves["split" if split else "shared"] = {}
        for capacity in (*CAPACITIES, None):
            counts = np.stack([reuse(seq, capacity, split) for seq in ids])
            unique, prior, same = np.moveaxis(counts, -1, 0)
            row = summarize(dict(prior_hits=prior, same_step_hits=same,
                                 misses=unique - prior - same))
            row["hit_fraction"] = float((prior + same).sum() / unique.sum())
            row["mean_hits_by_step"] = (prior + same).sum(-1).mean(0).tolist()
            series[str(capacity) if capacity else "unlimited"] = row
    return curves


def analyze(ids, prompts, n=512):
    build = prompts % 2 == 0
    layouts, scores, selected = fit(ids[build], n)
    test = ids[~build]
    results = compare(test, layouts, prompts[~build])
    cache = cache_sweep(test)
    natural = results["identity"]["legacy"]["token"]
    winner = results[selected]["legacy"]["token"]
    deltas = np.array([r["proxy_ms"] for r in results[selected]["change_per_prompt"]])
    metrics = {
        "fit_prompts": int(build.sum()), "test_prompts": int((~build).sum()),
        "test_steps": len(test) * test.shape[1], "ranked_ids": ids.size,
        "unique_per_token": natural["unique"], "natural_commands": natural["commands"],
        "selected_commands": winner["commands"], "selected_sectors": winner["sectors"],
        "selected_minus_natural_proxy_ms": winner["proxy_ms"] - natural["proxy_ms"],
        "prompts_improved": int((deltas < -1e-9).sum()),
        "prompts_worse": int((deltas > 1e-9).sum()),
        "shared_1024_hit_fraction": cache["shared"]["1024"]["hit_fraction"],
        "shared_unlimited_hit_fraction": cache["shared"]["unlimited"]["hit_fraction"],
    }
    return dict(metrics=metrics, chosen=selected, fit=scores, holdout=results,
                distinct_only=summarize(demand(test, 0)),
                all_frequency=frequency(ids, n), test_frequency=frequency(test, n),
                test_cache=cache,
                proxy=dict(source="sc64.n1.pkmorder.CARD[C]", max_distance=DISTANCE,
                           command_ms=COMMAND, additional_sector_ms=EXTRA,
                           sector_bytes=SECTOR_BYTES, measured_wall=False),
                numpy=np.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="P1c decode NPZ, or - to read stdin")
    args = parser.parse_args()
    source = io.BytesIO(sys.stdin.buffer.read()) if args.trace == "-" else args.trace
    print(json.dumps(analyze(*read_trace(source)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
