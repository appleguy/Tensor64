"""Fixed-size MoE bundles. Fit static and partitioned caches on other prompts.

Requests are sequences of layer-local expert IDs, one row per token. Each
router reveals its entire top-k together. Read hits before admitting misses
so one cold expert cannot evict a still-needed hot one at the same layer.
"""
from collections import Counter, OrderedDict
from functools import lru_cache


def frequencies(prompts, layers):
    by_layer = [Counter() for _ in range(layers)]
    for trace in prompts:
        for row in trace:
            for counter, group in zip(by_layer, row, strict=True):
                counter.update(group)
    return by_layer


def layout(pins, slots):
    """Most frequently used whole experts, with stable ties across layers."""
    order = sorted(((-n, l, e) for l, counts in enumerate(pins)
                    for e, n in counts.items()))
    return tuple((tuple(e for _, layer, e in order[:slots] if layer == i), 0)
                 for i in range(len(pins)))


def access(cache, group, pins, size):
    cold = []
    for e in group:
        if e in pins:
            continue
        if e in cache:
            cache.move_to_end(e)
        else:
            cold.append(e)
    if size:
        for e in cold:
            cache[e] = None
            if len(cache) > size:
                cache.popitem(last=False)
    return len(cold)


def replay(rows, plan):
    caches = [OrderedDict() for _ in plan]
    for row in rows:
        yield tuple(access(cache, group, pins, n)
                    for group, (pins, n), cache in zip(row, plan, caches, strict=True))


def global_lru(rows, slots):
    cache = OrderedDict()
    for row in rows:
        yield tuple(access(cache, [(l, e) for e in group], (), slots)
                    for l, group in enumerate(row))


def optimal_misses(rows, slots):
    """Perfect-future lower bound, free initial contents, optional bypass.

    Equal-cost objects with a separate transfer buffer. Each layer's
    instantaneous requests are a set. Retain the earliest next uses among
    the previous residents and that set. The exchange argument is Belady's:
    replacing a later use with an earlier one cannot increase misses.
    """
    if slots < 0:
        raise ValueError("negative capacity")
    groups = [tuple((l, e) for e in group) for row in rows for l, group in enumerate(row)]
    future, after = {}, [None] * len(groups)
    for i in reversed(range(len(groups))):
        after[i] = {e: future.get(e, len(groups)) for e in groups[i]}
        future.update(dict.fromkeys(groups[i], i))
    keep = {k: future[k] for k in sorted(future, key=future.get)[:slots]}
    misses = 0
    for group, following in zip(groups, after):
        misses += sum(e not in keep for e in group)
        keep.update(following)
        for k in sorted(keep, key=keep.get)[slots:]:
            del keep[k]
    return misses


def fit(train, layers, max_slots):
    """Optimize static pins + independent per-layer LRU by dynamic programming.

    Enumerate each layer's frequency-prefix length and LRU depth, keeping
    the least misses per footprint. No future access in the test prompt.
    Returns the trained allocation for every capacity through max_slots.
    """
    if not train or max_slots < 0:
        raise ValueError("need training sequences and a nonnegative capacity")
    freq = frequencies(train, layers)
    choices = []
    for layer, counts in enumerate(freq):
        order = tuple(sorted(counts, key=lambda e: (-counts[e], e)))
        options = {}
        groups = [[row[layer] for row in seq] for seq in train]
        for p in reversed(range(min(len(order), max_slots) + 1)):
            pins = order[:p]
            # Any depth smaller than top-k may still help once pinned IDs
            # have been removed from the stream.
            for size in range(min(max_slots, len(order)) - p + 1):
                if size == 0:
                    cost = sum(counts[e] for e in order[p:])
                else:
                    cost = 0
                    for seq in groups:
                        cache = OrderedDict()
                        for group in seq:
                            cost += access(cache, group, pins, size)
                        if cost >= options[p + size][0]:
                            break
                if p + size not in options or (cost, size) < options[p + size][:2]:
                    options[p + size] = (cost, size, pins)
        choices.append(options)

    @lru_cache(None)
    def solve(n, capacity):
        if n == 0:
            return 0, ()
        candidates = []
        for used, (cost, size, pins) in choices[n-1].items():
            if used > capacity:
                continue
            score, plan = solve(n-1, capacity - used)
            candidates.append((score + cost, plan + ((pins, size),)))
        return min(candidates)

    return [solve(layers, s)[1] for s in range(max_slots + 1)]
