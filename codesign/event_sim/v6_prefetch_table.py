"""Fixed-size v6 retrieval table, host budget, PI exclusions and late-list scoring."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean
import struct
import sys

from .tinybrain_v6 import LINKED_CONTEXT, body_plan
from .v6_prefetch import (EXPERTS, HOST, LAYERS, MS, PI_PAGE_BYTES, POOLS, STRESS, TOP,
                          W8_MMAC_S, WINDOW, charge, footprint, maps, profiles, propose,
                          read_trace, resolve, summarize)
from .v6_schedule import PAGE, replay, BANDS, BUNDLE, SECTOR

WIDTH = 8
RECENT = 64
EMPTY = 65535
ROW = LAYERS * WIDTH
LAST = LAYERS * TOP
# Count sensitivities for cached program dispatch, not measured MIPS timing.
PROBE = 128
LOOKUP = 256
PATCH = 128
MATCH = 128
SAVE = 512
SHAPES = ((32, 7), (128, 6), (128, 7), (128, 8))


def storage(limit):
    return dict(tags=2*limit, programs=limit*ROW, fallback=EXPERTS*ROW,
                recent=RECENT*(2+LAST), source_lba=4*LAYERS*EXPERTS,
                permanent_page_index=2*LAYERS*EXPERTS, temp_offsets=4*WIDTH,
                chooser_work=512)


def pack(scores, pinned):
    return bytes(2*k+p for k, p in propose(scores, pinned, WIDTH))


class Table:
    """Sorted token programs, top-one transition fallback and direct-mapped recent routes."""

    def __init__(self, train, pinned, limit):
        self.pinned = pinned
        histories = defaultdict(list)
        prior = [Counter() for _ in range(LAYERS)]
        neighbor = [defaultdict(Counter) for _ in range(LAYERS)]
        for step in train:
            if not 0 <= step.input_id < EMPTY:
                raise ValueError("token tag exceeds table width")
            histories[step.input_id].append(step.layers)
            for i, group in enumerate(step.layers):
                prior[i].update(group)
                if i:
                    neighbor[i][step.layers[i-1][0]].update(group)
        keys = sorted(sorted(histories, key=lambda k: (-len(histories[k]), k))[:limit])
        self.tags = struct.pack(f"<{limit}H", *(keys + [EMPTY]*(limit - len(keys))))
        self.programs = bytearray(ROW * limit)
        self.fallback = bytearray(ROW * EXPERTS)
        self.recent = bytearray([255]) * ((LAST+2)*RECENT)
        for i in range(LAYERS):
            prob = tuple(prior[i][k]/len(train) for k in range(EXPERTS))
            for j, token in enumerate(keys):
                freq = Counter(k for row in histories[token] for k in row[i])
                scores = [freq[k]+2*p for k, p in enumerate(prob)]
                at = j*ROW + i*WIDTH
                self.programs[at:at+WIDTH] = pack(scores, pinned[i])
            for j in range(EXPERTS):
                scores = [neighbor[i][j][k]+8*p for k, p in enumerate(prob)]
                at = j*ROW + i*WIDTH
                self.fallback[at:at+WIDTH] = pack(scores, pinned[i])

    def lookup(self, token):
        if not 0 <= token < EMPTY:
            raise ValueError("invalid table key")
        probes = 0
        lo, hi = 0, len(self.tags)//2
        while lo < hi:
            mid = (lo+hi)//2
            candidate = struct.unpack_from("<H", self.tags, 2*mid)[0]
            probes += 1
            if candidate == token:
                return "table", mid, probes
            if candidate < token:
                lo = mid+1
            else:
                hi = mid
        slot = (token % RECENT)*(LAST+2)
        hit = struct.unpack_from("<H", self.recent, slot)[0] == token
        return "recent" if hit else "fallback", slot, probes+1

    def choose(self, lookup, layer, previous_top, n):
        kind, slot, _ = lookup
        if not 1 <= n <= WIDTH:
            raise ValueError("invalid temporary capacity")
        program = []
        if kind == "table":
            at = slot*ROW + layer*WIDTH
            program = self.programs[at:at+n]
        else:
            if kind == "recent":
                start = slot + 2 + layer*TOP
                for key in self.recent[start:start+TOP]:
                    if key not in self.pinned[layer]:
                        program.append(2*key)
                    program.append(2*key+1)
            at = previous_top*ROW + layer*WIDTH
            for request in self.fallback[at:at+WIDTH]:
                if len(program) >= n:
                    break
                if request not in program:
                    program.append(request)
        return [divmod(request, 2) for request in program[:n]]

    def remember(self, token, routes):
        at = (token % RECENT)*(LAST+2)
        struct.pack_into("<H", self.recent, at, token)
        self.recent[at+2:at+2+LAST] = bytes(k for row in routes for k in row)


def intervals(plan, resource):
    groups = []
    for t in sorted((s for s in plan.spans if resource in s.resources), key=lambda s: s.start):
        if groups and groups[-1][1] == t.start:
            groups[-1][1] = t.end
        else:
            groups.append([t.start, t.end])
    return groups


def blockers(calendar, start, duration):
    """First slot for an entire host read, without displacing fixed work."""
    cursor = start
    blocked = []
    for begin, end, kind in sorted((a, b, key) for key, spans in calendar.items() for a, b in spans):
        if cursor+duration <= begin:
            break
        if cursor < end:
            blocked.append(kind)
            cursor = end
    return cursor, blocked


def calendar(service, n, stress, busy):
    slip, slow, _ = STRESS[stress]
    at = ceil(slip/MS)
    jobs = []
    for j in range(1, n+1):
        at += ceil(service.dat[j]*(1+slow)) + service.gaps[j]
        visible = at + service.visibility
        free, blocked = blockers(busy, visible, service.poll)
        jobs.append(dict(job=j, visible=visible, free=free, blockers=blocked))
    return dict(jobs=jobs, **charge(service, n, WINDOW, stress))


def classify(prompts):
    """Analysis only. Group steady inputs by prefix matches and past availability."""
    result = []
    for fold, seq in enumerate(prompts):
        others = [s[1:] for i, s in enumerate(prompts) if i != fold]
        trained = {s.input_id for t in others for s in t}
        matching = list(others)
        online = set()
        for index, step in enumerate(seq[1:]):
            key = step.input_id
            matching = [s for s in matching if index < len(s) and s[index].input_id == key]
            shared = "all_lead" if len(matching) == len(others) else "pair_lead" if matching else "suffix"
            seen = "training" if key in trained else "online_only" if key in online else "unseen"
            result.append((fold, index+1, shared, seen))
            online.add(key)
    return result


def select(prompts, control, pool, limit, n):
    rows = []
    for fold, seq in enumerate(prompts):
        assignments = maps(control, pool, fold, n)
        pinned = [{k for l, k in assignments if l == i} for i in range(LAYERS)]
        train = [step for j, steps in enumerate(prompts) if j != fold for step in steps[1:]]
        table = Table(train, pinned, limit)
        for step in seq[1:]:
            chosen = table.lookup(step.input_id)
            kind, _, probes = chosen
            previous_top = 0
            masks, codes, requests = [], [], []
            for i in range(LAYERS):
                proposal = table.choose(chosen, i, previous_top, n)
                group = step.layers[i]
                code, mask = resolve(proposal, pinned[i], group)
                requests.append([2*k + page for k, page in proposal])
                codes.append(code)
                masks.append(mask)
                previous_top = group[0]
            table.remember(step.input_id, step.layers)
            # Pay for one token search, once-per-layer dispatch and patch,
            # four rank matches after routing and a final route-cache update.
            dispatch = LOOKUP + PATCH*n + (TOP*PATCH if kind == "recent" else 0)
            pre = probes*PROBE + LAYERS*dispatch
            host = pre + LAYERS*TOP*MATCH + SAVE
            rows.append(dict(kind=kind, probes=probes, pre=pre, host=host,
                             masks=masks, codes=codes, requests=requests))
    return rows


def breakdown(groups, rows, gains):
    buckets = defaultdict(list)
    for idx, (fold, step, lead, seen) in enumerate(groups):
        for key in ("all", f"fold{fold}", lead, seen, rows[idx]["kind"],
                    "lead" if lead != "suffix" else "generated_suffix"):
            buckets[key].append(idx)
    report = {}
    for name, indices in buckets.items():
        values = [gains[i] for i in indices]
        report[name] = dict(steps=len(indices), gain_ms=mean(values),
                            slower=sum(g < 0 for g in values), worst_gain_ms=min(values),
                            useful_pages=mean(sum(m.bit_count() for m in rows[i]["masks"])
                                              for i in indices))
    return report


def score(rows, n, groups, old, profile, table, service, busy, baseline=None):
    reference = old["scenarios"]["256_band"][profile]["expert_count"]
    whole = old["scenarios"]["2448_band"][profile]["expert_count"]
    anchor = [c + b - w for c, b, w in zip(old["original_count"], reference, whole, strict=True)]
    wall = [sum(table[k] for k in r["codes"]) for r in rows]
    if baseline is not None:
        extra = charge(service, n, WINDOW, "nominal")["total"]
        if [t + LAYERS*extra for t in wall] != baseline:
            raise ValueError("larger predictor changed")
    useful = sum(sum(m.bit_count() for m in r["masks"]) for r in rows)
    issued = len(rows) * LAYERS * n
    scenarios = {}
    for stress in STRESS:
        cal = calendar(service, n, stress, busy)
        fixed = LAYERS * (service.post[0] + service.poll + cal["drain"])
        slowdown = STRESS[stress][2]
        # Charge concurrent pressure only where fixed PI is scheduled to run.
        start = ceil(STRESS[stress][0]/MS)
        simultaneous = sum(max(0, min(b, start+cal["raw"]) - max(a, start)) for a,b in busy["pi"])
        fixed += ceil(simultaneous * slowdown) * LAYERS
        late = sum((m >> cal["ready"]).bit_count() for row in rows for m in row["masks"])
        gain = [(b - t - fixed - row["host"]) * MS for b, t, row in zip(reference, wall, rows, strict=True)]
        elapsed = [c*MS - g for c, g in zip(anchor, gain, strict=True)]
        scenarios[stress] = dict(
            calendar=cal, simultaneous_pi=simultaneous,
            late_used_bytes=late*PI_PAGE_BYTES, late_unused_bytes=(
                (n-cal["ready"])*len(rows)*LAYERS-late)*PI_PAGE_BYTES,
            drain_ms=cal["drain"]*MS*LAYERS, elapsed_ms=summarize(elapsed),
            delta_ms=summarize([-g for g in gain]), grouped=breakdown(groups, rows, gain))
        if stress == "nominal":
            scenarios[stress]["gains_ms"] = gain
    pre = [r["pre"] + LAYERS*service.post[0] for r in rows]
    return dict(profile=service.name, issued=issued*PI_PAGE_BYTES, useful=useful*PI_PAGE_BYTES,
                wasted=(issued-useful)*PI_PAGE_BYTES, pick_post_ms=summarize([x*MS for x in pre]),
                host_count=mean(r["host"] for r in rows), scenarios=scenarios)


def compare(prompts, control, large, prices, services):
    plan = body_plan(128, "image_c", W8_MMAC_S)
    busy = {key: intervals(plan, key) for key in ("cpu", "pi")}
    groups = classify(prompts)
    base = footprint((8, 8, 8), 1, context=LINKED_CONTEXT)["rdram_bytes"]
    report = dict(body=busy, window=WINDOW, groups=groups, base_rdram=base,
                  host_count=dict(probe=PROBE, lookup=LOOKUP, patch=PATCH, match=MATCH, save=SAVE))
    for pool in POOLS:
        old = control[pool]
        if [list(g[:2]) for g in groups] != old["steps"]:
            raise ValueError("step indices changed")
        result = {}
        for limit, n in SHAPES:
            rows = select(prompts, control, pool, limit, n)
            space = storage(limit)
            if base + sum(space.values()) > (8 << 20):
                raise ValueError("table does not fit fixed RDRAM proxy")
            stats = [score(rows, n, groups, old, j, prices[j], service, busy)
                     for j, service in enumerate(services)]
            entry = dict(storage=space, profiles=stats)
            if limit == 128 and n == 7:
                entry["rows"] = rows
            result[f"table{limit}_{n}"] = entry
        # Keep the frozen larger predictor. Report both zero lookup and
        # its original illustrative 0.1 ms/layer from the source file.
        for n in (7, 8):
            prior = large[pool][str(n)]["causal"]
            rows = [dict(kind="large", masks=[m for _, m in row],
                         codes=[code for code, _ in row], pre=0, host=0)
                    for fold in prior["layers"] for row in fold]
            stats = [score(rows, n, groups, old, j, prices[j], s, busy,
                           prior["stats"][j]["scenarios"]["nominal"]["step_count"])
                     for j, s in enumerate(services)]
            result[f"unpriced_{n}"] = dict(profiles=stats, original_host=HOST)
        report[pool] = result
    return report


def remap(service, group, addresses, scratch):
    """Rebind every reader in rank order to independent page-aligned destinations."""
    lengths = [sum((key, page) in addresses for page in (0, 1)) for key in group]
    # Aligned dummy source serves only to generate relative offsets and prices.
    sources = [(p*PAGE, 0) for p in lengths]
    plan = replay(service, sources, scratch, detail=True)
    offsets = [0]*TOP
    for event in plan["events"]:
        if event["kind"] != "pi":
            continue
        rank = event["band"] // BANDS
        page, within = divmod(offsets[rank], PI_PAGE_BYTES)
        if page < lengths[rank]:
            event["cart"] = addresses[group[rank], page]+within
            # Full-band policy can still wait for a following scratch fragment.
            if event["head"] < event["required"]:
                raise ValueError("band started before observed HEAD")
        elif event["cart"] != scratch + offsets[rank]:
            raise ValueError("incorrect scratch reader")
        if event["cart"] % PI_PAGE_BYTES + event["size"] > PI_PAGE_BYTES:
            raise ValueError("reader crossed PI page")
        offsets[rank] += event["size"]
    if offsets != [BUNDLE*SECTOR]*TOP:
        raise ValueError("incomplete ordered reads")
    return plan


def example(prompts, control, report, services):
    """Export the full USB token with the smallest nominal profile-one gain."""
    pool = "full_usb"
    old = control[pool]
    entry = report[pool]["table128_7"]
    deltas = entry["profiles"][0]["scenarios"]["nominal"]["gains_ms"]
    index = min(range(len(deltas)), key=deltas.__getitem__)
    fold, step = old["steps"][index]
    row = entry["rows"][index]
    route = prompts[fold][step].layers
    pins = old["pin_maps"][fold][str(PAGE)]
    scratch = old["layout"]["cold_scratch"][0]
    output = dict(pool=pool, fold=fold, step=step, lookup=row["kind"], probes=row["probes"],
                  gain_ms=deltas[index], body=report["body"], window=WINDOW, layers=[])
    dispatch = (row["pre"] - PROBE*row["probes"])//LAYERS
    totals = [row["host"]]*len(services)
    for i, group in enumerate(route):
        addresses = {(key, 0):addr for layer, key, addr in pins[:-7] if layer == i}
        requests = [divmod(x, 2) for x in row["requests"][i]]
        jobs = []
        for j, ((key, page), (_, _, dest)) in enumerate(zip(requests, pins[-7:], strict=True)):
            if (key, page) in addresses or (page and (key, 0) not in addresses):
                raise ValueError("invalid issue order")
            addresses[key, page] = dest
            jobs.append(dict(key=key, sector=page*PAGE, sectors=PAGE, cart=dest,
                             used=bool(row["masks"][i] & (1<<j))))
        item = dict(layer=i, group=group, early=jobs, pick=dispatch + (0 if i else PROBE*row["probes"]),
                    match=TOP*MATCH, profiles=[])
        for j, s in enumerate(services):
            plan = remap(s, group, addresses, scratch)
            cal = entry["profiles"][j]["scenarios"]["nominal"]["calendar"]
            if cal["ready"] != 7:
                raise ValueError("late nominal example")
            totals[j] += s.post[0] + s.poll + plan["count"]["wall"]
            item["profiles"].append(dict(name=s.name, post=s.post[0], jobs=cal["jobs"],
                                         read=[WINDOW, WINDOW+s.poll], demand=plan))
        output["layers"].append(item)
    for j, total in enumerate(totals):
        base = old["scenarios"]["256_band"][j]["expert_count"][index]
        projected = entry["profiles"][j]["scenarios"]["nominal"]["gains_ms"][index]
        if abs((base-total)*MS - projected) > 1e-7:
            raise ValueError("rebound PI trace differs from projected gain")
    output["remember"] = SAVE
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="v6 STEP file or -")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("placement", type=Path)
    parser.add_argument("large", type=Path)
    parser.add_argument("--example", type=Path, help="emit only a rebound token from saved table.json")
    args = parser.parse_args()
    with sys.stdin if args.trace == "-" else open(args.trace) as stream:
        arms, _ = read_trace(stream)
    resident = json.loads((args.evidence / "chain-resident-measured/comparison.json").read_text())
    watch = json.loads((args.evidence / "chain-resident-watch-measured/comparison.json").read_text())
    prompts = list(arms[8, "free"].values())
    control = json.loads(args.control.read_text())
    services = profiles(watch, resident)
    if args.example:
        result = example(prompts, control, json.loads(args.example.read_text()), services)
    else:
        result = compare(prompts, control, json.loads(args.large.read_text()),
                         json.loads(args.placement.read_text())["wall_table"], services)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
