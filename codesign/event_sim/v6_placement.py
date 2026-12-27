"""Optimize static v6 prefix pages by exposed wall on other prompts only."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean
import sys

from .v6_schedule import (LAYERS, MS, PAGE, PI_PAGE_BYTES, TOP, memory,
                          profiles, read_trace, replay, summarize)

EXPERTS = 24
WEIGHTS = tuple(3**i for i in range(TOP))


def wall_table(services, scratch):
    """Physical page alignment makes the price depend only on the four lengths."""
    table = [[0] * 3**TOP for _ in services]
    for pattern in product(range(3), repeat=TOP):
        code = sum(w * n for w, n in zip(WEIGHTS, pattern))
        sources = [(n * PAGE, scratch + (10 + 2 * rank) * PI_PAGE_BYTES)
                   for rank, n in enumerate(pattern)]
        for row, service in zip(table, services):
            row[code] = replay(service, sources, scratch)["count"]["wall"]
    return table


def encode(pins, experts):
    return sum(pins[key] * weight for key, weight in zip(experts, WEIGHTS, strict=True))


def layer_frontier(groups, prices, maximum):
    """Greedy path, repricing joint interactions after each extra page."""
    pins = [0] * EXPERTS
    cost = sum(groups.values()) * prices[0]
    yield cost, tuple(pins)
    for _ in range(EXPERTS * maximum):
        delta = [0] * EXPERTS
        for group, count in groups.items():
            code = encode(pins, group)
            for key, weight in zip(group, WEIGHTS):
                if pins[key] < maximum:
                    delta[key] += count * (prices[code + weight] - prices[code])
        change, key = min((d, i) for i, d in enumerate(delta) if pins[i] < maximum)
        cost += change
        pins[key] += 1
        yield cost, tuple(pins)


def combine(frontiers, budget, pair_slots):
    """Exact whole-token budget allocation over the supplied layer paths.

    For 77 and 55 page pools, one stranded page per pool prevents an all-pair
    solution at 132. Track whether any single exists to resolve that case.
    """
    if budget // 2 - pair_slots > 1:
        raise ValueError("expected at most two pools")
    states = {(0, False): (0, ())}
    for path in frontiers:
        new = {}
        for n, (cost, pins) in enumerate(path):
            single = 1 in pins
            for (used, has_single), (prior, plan) in states.items():
                if n + used > budget:
                    continue
                key = n + used, single or has_single
                if key not in new or prior + cost < new[key][0]:
                    new[key] = prior + cost, plan + (pins,)
        states = new
    return min(v for (used, single), v in states.items()
               if used == budget and (single or used // 2 <= pair_slots))[1]


def pack(plan, pages):
    """Assign adjacent pairs before singles. Never cross a reserved region."""
    available = set(pages)
    rows = []
    for length in (2, 1):
        for layer, pins in enumerate(plan):
            for key, n in enumerate(pins):
                if n != length:
                    continue
                address = min(a for a in available if a + (n - 1) * PI_PAGE_BYTES in available)
                for i in range(n):
                    available.remove(address + i * PI_PAGE_BYTES)
                rows.append((layer, key, n, address))
    if available:
        raise ValueError("incomplete page assignment")
    return rows


def costs(plan, layers, prices):
    return sum(prices[encode(pins, group)] for pins, group in zip(plan, layers, strict=True))


def compare(prompts, reference, services):
    layout, _ = memory(False)
    table = wall_table(services, layout["cold_scratch"][0])
    # Minimize summed wall in the two service records, with equal weight.
    price = [sum(pair) for pair in zip(*table, strict=True)]
    result = {"profiles": [s.name for s in services], "wall_table": table}
    steps = [(fold, step) for fold, rows in enumerate(prompts) for step in range(1, len(rows) + 1)]
    if len(steps) != 535 or len(prompts) != 7:
        raise ValueError("expected seven prompts and 535 steady steps")
    groups = [[Counter(row[i] for row in rows) for i in range(LAYERS)] for rows in prompts]
    contexts = {}
    for name, bounded in (("full_usb", False), ("bounded_usb", True)):
        layout, pages = memory(bounded)
        old = reference[name]
        if old["layout"] != layout or old["steps"] != [list(s) for s in steps]:
            raise ValueError("control geometry or step identity mismatch")
        contexts[name] = pages, old
        result[name] = {}
    for maximum in (1, 2):
        plans = {name: [] for name in contexts}
        for holdout in range(len(prompts)):
            training = [sum((counts[layer] for i, counts in enumerate(groups) if i != holdout), Counter())
                        for layer in range(LAYERS)]
            paths = [list(layer_frontier(counts, price, maximum)) for counts in training]
            for name, (pages, old) in contexts.items():
                pool_sizes = Counter(a < layout["usb"][0] for a in pages)
                pair_slots = sum(size // 2 for size in pool_sizes.values())
                plan = combine(paths, len(pages), pair_slots)
                base = [[0] * EXPERTS for _ in range(LAYERS)]
                for layer, key, _ in old["pin_maps"][holdout][str(PAGE)]:
                    base[layer][key] = 1
                train_delta = sum(n * (price[encode(plan[i], g)] - price[encode(base[i], g)])
                                  for i, layer in enumerate(training) for g, n in layer.items())
                plans[name].append(dict(
                    assignment=pack(plan, pages), layer_pages=list(map(sum, plan)),
                    train_delta_ms=train_delta * MS / (len(table) * (len(steps) - len(prompts[holdout]))),
                    held_out=[[costs(plan, row, prices) for row in prompts[holdout]] for prices in table],
                    control=[[costs(base, row, prices) for row in prompts[holdout]] for prices in table]))
        for name, folds in plans.items():
            old = contexts[name][1]
            stats = []
            for index, service in enumerate(services):
                baseline = old["scenarios"]["256_band"][index]
                control = [ticks for f in folds for ticks in f["control"][index]]
                if control != baseline["expert_count"] or service.name != baseline["profile"]:
                    raise ValueError("frozen frequency control changed")
                selected = [ticks for f in folds for ticks in f["held_out"][index]]
                delta = [(a - b) * MS for a, b in zip(selected, control, strict=True)]
                whole = old["scenarios"]["2448_band"][index]["expert_count"]
                against_original = [(a - b) * MS for a, b in zip(selected, whole, strict=True)]
                elapsed = [b * MS + d for b, d in zip(old["original_count"], against_original, strict=True)]
                stats.append(dict(profile=service.name, delta_ms=summarize(delta),
                                  anchored_ms=summarize(elapsed), original_delta_ms=summarize(against_original),
                                  slower=sum(d > 0 for d in delta), faster=sum(d < 0 for d in delta),
                                  slower_than_original=sum(d > 0 for d in against_original),
                                  prompt_ms=[(mean(f["held_out"][index]) - mean(f["control"][index])) * MS
                                             for f in folds]))
            for f in folds:
                del f["control"]
            result[name][maximum] = dict(folds=folds, stats=stats)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="native v6 STEP file or - for stdin")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    with sys.stdin if args.trace == "-" else open(args.trace) as stream:
        arms, _ = read_trace(stream)
    prompts = [[p.layers for p in seq[1:]] for seq in arms[8, "free"].values()]
    resident = json.loads((args.evidence / "chain-resident-measured/comparison.json").read_text())
    watch = json.loads((args.evidence / "chain-resident-watch-measured/comparison.json").read_text())
    report = compare(prompts, json.loads(args.control.read_text()), profiles(watch, resident))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
