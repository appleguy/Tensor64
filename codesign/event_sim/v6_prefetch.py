"""Bound and price temporary v6 expert pages during fixed work on saved routes.

The oracle can see a group's four keys. Every deployable policy must emit
pages from history before resolving the group. Costs in Count unless noted.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys

from .tinybrain_v6 import W8_MMAC_S, fixed_body, footprint
from .v6_placement import EXPERTS, WEIGHTS
from .v6_schedule import (IDLE_COUNT, LAYERS, MS, PAGE, PI_PAGE_BYTES, TOP,
                          memory, profiles, read_trace, summarize)

WINDOW = fixed_body(128, "image_c", W8_MMAC_S) // LAYERS
POOLS = ("full_usb", "bounded_usb")
BUDGETS = (1, 2, 4, 6, 7, 8)


def encode(lengths):
    return sum(n*w for n, w in zip(lengths, WEIGHTS, strict=True))


def windows(service, n, *, lead=WINDOW, slowdown=0, slip=0):
    """Post before fixed work. Do not poll or use PI until its router finishes."""
    if not 1 <= n <= 8 or min(lead, slowdown, slip) < 0:
        raise ValueError("bad lookahead")
    raw = 0
    visible = []
    # First n recorded 256-sector jobs. Charge each its preceding gap.
    for i in range(1, n+1):
        raw += ceil(service.dat[i] * (1 + slowdown)) + service.gaps[i]
        visible.append(raw + service.visibility)
    # Pay launch and scheduling slippage on the host. Shorten useful lead
    # for other delayed submissions, conservatively exposing excess delay.
    now = max(lead - slip, 0)
    ready = sum(t <= now + service.poll // 2 for t in visible)
    polls = 1
    while now + service.poll // 2 < visible[-1]:
        now += service.poll + IDLE_COUNT
        polls += 1
    drain = (polls - 1) * (service.poll + IDLE_COUNT)
    return dict(raw=raw, ready=ready, slack=lead-slip-visible[-1], drain=drain,
                polls=polls, extra=service.post[0] + max(0, slip-lead) + service.poll + drain)


def maps(control, pool, fold, n):
    """Displace the final n keys of the training-only frequency order."""
    rows = control[pool]["pin_maps"][fold][str(PAGE)]
    return {(layer, key) for layer, key, _ in rows[:len(rows)-n]}


def bounds(prompts, control, prices, services):
    """Optimistic minimum over feasible 0/1/2-page rank patterns per group."""
    @lru_cache(None)
    def oracle(prefix, budget):
        legal = [encode(option) for option in product(*(range(p, 3) for p in prefix))
                 if sum(option) - sum(prefix) <= budget]
        return [min(table[code] for code in legal) for table in prices]

    result = dict(window=WINDOW, page_bytes=PI_PAGE_BYTES, budgets={})
    for pool in POOLS:
        layout, pages = memory(pool == "bounded_usb")
        old = control[pool]
        if old["layout"] != layout:
            raise ValueError("control layout changed")
        result[pool] = {}
        for n in (0, *BUDGETS):
            costs = [[] for _ in prices]
            upper = [0] * len(prices)
            steps = []
            for fold, seq in enumerate(prompts):
                rows = old["pin_maps"][fold][str(PAGE)]
                if [a for _, _, a in rows] != pages:
                    raise ValueError("unexpected pin order")
                pins = maps(control, pool, fold, n)
                for index, step in enumerate(seq[1:], 1):
                    steps.append([fold, index])
                    codes = [tuple(int((i, k) in pins) for k in group)
                             for i, group in enumerate(step.layers)]
                    for j, table in enumerate(prices):
                        costs[j].append(sum(table[encode(code)] for code in codes))
                        upper[j] += sum(oracle(code, n)[j] for code in codes)
            if steps != old["steps"]:
                raise ValueError("step identity changed")
            base = old["scenarios"]["256_band"]
            if not n:
                if any(row != base[j]["expert_count"] or base[j]["profile"] != services[j].name
                       for j, row in enumerate(costs)):
                    raise ValueError("frozen control changed")
                continue
            result[pool][n] = [
                dict(displaced_ms=(mean(row) - mean(base[j]["expert_count"])) * MS,
                     oracle_gain_ms=(mean(base[j]["expert_count"]) - upper[j]/len(row)) * MS)
                for j, row in enumerate(costs)]
    for n in BUDGETS:
        result["budgets"][n] = [windows(s, n) for s in services]
    return result


def predictions(prompts, holdout):
    """Yield scores before accessing the evaluated route. Only input and prefix are live."""
    training = [step for i, seq in enumerate(prompts) if i != holdout for step in seq[1:]]
    prior = [Counter() for _ in range(LAYERS)]
    follow = [defaultdict(Counter) for _ in range(LAYERS)]
    by_input = defaultdict(list)
    for step in training:
        by_input[step.input_id].append(step.layers)
        for i, keys in enumerate(step.layers):
            prior[i].update(keys)
            if i:
                for key in step.layers[i-1]:
                    follow[i][key].update(keys)
    frequency = [tuple(c[k] / len(training) for k in range(EXPERTS)) for c in prior]
    seq = prompts[holdout]
    prev = seq[0].layers
    for index, step in enumerate(seq[1:], 1):
        # An optional head-time L0 post uses only the previous group and prior.
        prefix = ()
        history = by_input[step.input_id]
        for i, freq in enumerate(frequency):
            recent = tuple((TOP - prev[i].index(k)) if k in prev[i] else 0.1 * freq[k]
                           for k in range(EXPERTS))
            # Shrink each transition histogram by eight global observations.
            # Same input-token history receives two observations of smoothing.
            matched = Counter(k for row in history for k in row[i])
            adjacent = [follow[i][key] for key in prefix]
            denom = [8 + sum(c.values()) / TOP for c in adjacent]
            def score(k):
                neighbor = (mean((c[k] + 8*freq[k])/n for c, n in zip(adjacent, denom))
                            if adjacent else freq[k])
                return matched[k] + neighbor + freq[k]
            causal = tuple(score(k) for k in range(EXPERTS))
            yield index, i, dict(frequency=freq, previous=recent, causal=causal)
            prefix = step.layers[i]
        by_input[step.input_id].append(step.layers)
        prev = step.layers


def propose(scores, static, n):
    """Return (expert, page) requests in predicted utility order, no duplicate pins."""
    options = []
    for key, score in enumerate(scores):
        if key not in static:
            options.append((-score, key, 0))
        options.append((-0.9*score, key, 1))
    return [(key, page) for _, key, page in sorted(options)[:n]]


def resolve(requests, static, group):
    """Use only exact matches. PI reads the router's original rank order."""
    pages = {k: int(k in static) for k in group}
    hits = 0
    for j, (key, page) in enumerate(requests):
        if key in pages:
            if page != pages[key]:
                raise ValueError("non-contiguous or duplicate match")
            pages[key] += 1
            hits |= 1 << j
    return encode(pages.values()), hits


# No speculative PI. The host posts before starting the fixed phase, then
# takes the first proof of HEAD after the router. An entire late list drains.
STRESS = {"nominal": (0, 0, 0), "slip_2ms_sd10": (2, .10, .01), "slip_4ms_sd20": (4, .20, .02)}
HOST = ceil(.1 / MS)  # illustrative host lookup and planning allowance per layer


def charge(service, n, lead, stress):
    slip, slow, contention = STRESS[stress]
    w = windows(service, n, lead=lead, slowdown=slow, slip=ceil(slip / MS))
    # Expose host work separately. Sensitivity charges fixed-path contention
    # for simultaneous service without increasing speculative lead.
    overlap = min(w["raw"], max(0, lead-ceil(slip/MS)))
    return dict(w, total=w["extra"] + HOST + ceil(overlap * contention))


def evaluate(rows, n, service, table, head, use_head, base, old):
    """Paired whole-token differences. Mask bit j retains the fate of issued job j."""
    steady = [t for group in rows for t in group]
    count = len(steady)
    useful = [sum(mask.bit_count() for _, mask in token) for token in steady]
    # The last head of each prompt can also speculatively post and lose.
    # Charge one unused L0 list to each terminal step, including length stops.
    ends = set()
    cursor = 0
    for group in rows:
        cursor += len(group)
        if use_head:
            ends.add(cursor - 1)
    issued = (count * LAYERS + len(ends)) * n
    costs = [sum(table[code] for code, _ in token) for token in steady]
    scenarios = {}
    for stress in STRESS:
        body = charge(service, n, WINDOW, stress)
        early = charge(service, n, head + WINDOW, stress) if use_head else body
        terminal = charge(service, n, head, stress) if use_head else None
        late_useful = sum((mask >> (body if i else early)["ready"]).bit_count()
                          for token in steady for i, (_, mask) in enumerate(token))
        fixed = early["total"] + (LAYERS - 1) * body["total"]
        totals = [cost + fixed + (terminal["total"] if i in ends else 0)
                  for i, cost in enumerate(costs)]
        delta = [(t - b) * MS for t, b in zip(totals, base["expert_count"], strict=True)]
        anchored = [(original + t - b) * MS for original, t, b in zip(
            old["original_count"], totals, old["scenarios"]["2448_band"][base["index"]]["expert_count"],
            strict=True)]
        prompt_means = []
        cursor = 0
        for group in rows:
            prompt_means.append(mean(delta[cursor:cursor + len(group)]))
            cursor += len(group)
        scenarios[stress] = dict(delta_ms=summarize(delta), projected_ms=summarize(anchored),
                                 prompt_delta_ms=prompt_means, faster=sum(t < 0 for t in delta),
                                 slower=sum(t > 0 for t in delta), body=body, first=early,
                                 late_useful_bytes=late_useful * PI_PAGE_BYTES,
                                 drain_ms=(early["drain"] + (LAYERS - 1)*body["drain"]
                                           + (len(ends)*terminal["drain"]/count if ends else 0)) * MS)
        if stress == "nominal":
            scenarios[stress]["step_count"] = totals
    return dict(profile=service.name, issued_bytes=issued*PI_PAGE_BYTES,
                useful_bytes=sum(useful)*PI_PAGE_BYTES, wasted_bytes=(issued-sum(useful))*PI_PAGE_BYTES,
                per_step_useful_pages=mean(useful), per_step_extra_sd_mb=(issued-sum(useful))*PI_PAGE_BYTES/count/1e6,
                scenarios=scenarios)


def price(prompts, control, prices, services, head):
    # One list per layer. Same slots available again after all prior PI joins.
    result = dict(window=WINDOW, head=head, host=HOST, stress=STRESS,
                  base_rdram=footprint((8, 8, 8), 1)["rdram_bytes"])
    budgets = (4, 7, 8)
    plans = {(pool, n, method): [] for pool in POOLS for n in budgets
             for method in ("frequency", "previous", "causal", "head_previous")}
    examples = {}
    for fold, seq in enumerate(prompts):
        pins = {}
        for pool in POOLS:
            for n in budgets:
                assigned = maps(control, pool, fold, n)
                pins[pool, n] = [{k for l, k in assigned if l == i} for i in range(LAYERS)]
        for rows in plans.values():
            rows.append([[] for _ in seq[1:]])
        for index, i, scores in predictions(prompts, fold):
            for (pool, n), pinned in pins.items():
                static = pinned[i]
                choices = {kind: propose(values, static, n) for kind, values in scores.items()}
                # This arm only differs at L0. No current input or new-layer feature at head time.
                choices["head_previous"] = choices["causal" if i else "previous"]
                group = seq[index].layers[i]
                for kind, requests in choices.items():
                    record = resolve(requests, static, group)
                    plans[pool, n, kind][fold][index - 1].append(record)
                if not fold and index == 1:
                    examples.setdefault(f"{pool}_{n}", []).append(
                        dict(layer=i, proposals=choices["causal"], actual=group,
                             static=sorted(static), destinations=[
                                 row[2] for row in control[pool]["pin_maps"][fold][str(PAGE)][-n:]]))
    result["examples"] = examples
    for (pool, n, method), rows in plans.items():
        old = control[pool]
        stats = [evaluate(rows, n, s, prices[j], head, method == "head_previous",
                          dict(old["scenarios"]["256_band"][j], index=j), old)
                 for j, s in enumerate(services)]
        entry = dict(stats=stats)
        if method == "causal":
            entry["layers"] = rows
        result.setdefault(pool, {}).setdefault(n, {})[method] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="v6 STEP file or -")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("placement", type=Path)
    parser.add_argument("--bounds", action="store_true")
    args = parser.parse_args()
    with sys.stdin if args.trace == "-" else open(args.trace) as stream:
        arms, _ = read_trace(stream)
    prompts = list(arms[8, "free"].values())
    control = json.loads(args.control.read_text())
    prices = json.loads(args.placement.read_text())["wall_table"]
    resident = json.loads((args.evidence / "chain-resident-measured/comparison.json").read_text())
    watch = json.loads((args.evidence / "chain-resident-watch-measured/comparison.json").read_text())
    services = profiles(watch, resident)
    if args.bounds:
        result = bounds(prompts, control, prices, services)
    else:
        historical = json.loads((args.evidence / "resident-history-integration/replay.json").read_text())
        terms = historical["layouts"]["full_usb"]["histories"]["static"]["scenarios"]["resident"]["128"]["count"]
        if terms["fixed_body"] != WINDOW * LAYERS:
            raise ValueError("wrong body lead")
        result = price(prompts, control, prices, services, round(terms["head"]))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
