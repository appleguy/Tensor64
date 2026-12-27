"""Search SD release cuts and final down-projection tiles on pinned Think c128."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import accumulate
import json
from math import ceil
from pathlib import Path
from statistics import linear_regression, mean, median
import sys

from .cart_schedule import EarlySD, RESOURCES, early_issue, staging_metrics
from .image_c_sd import PI_PAGE_BYTES
from .projection_tick import PI_SETUP_US, TICK_HZ
from .resource_dag import chrome_trace, schedule_tasks
from .tinybrain_replay import OBSERVED_STEPS
from .tinybrain_staging import recorded_tasks, staged_inputs
from .tinybrain_tick import (EXPERT, EXPERT_BYTES, LAYERS, MIB, SD_BYTES,
                             decode_tasks, expert_slabs, geometry, holdout_rankings, holdout_routes)

MS = 1000 / TICK_HZ
LAYOUT = geometry(128, 8)
STAGE = 56 * MIB - 2 * SD_BYTES
PIN_BASE = MIB + LAYOUT["resident_matrix_bytes"]
HIGH = 57 * MIB
LOW_PINS = (STAGE - PIN_BASE) // EXPERT_BYTES
CAPS = {"reference": LAYOUT["cart_expert_bundles"], "full_usb": LOW_PINS,
        "bounded_usb": LOW_PINS + (64 * MIB - (128 << 10) - HIGH) // EXPERT_BYTES}
CONTROL = (256, 256, 69)


@dataclass(frozen=True)
class Choice:
    sectors: tuple = CONTROL
    tail_tiles: int | None = None


def candidates():
    """Last miss only. Preserve early jobs on other misses to feed the queue."""
    yield Choice()
    yield Choice((252, 256, 73))
    for tail in (None, 1, 2, 3, 4, 5):
        slabs = [size for mat in EXPERT for size, _ in expert_slabs(mat, tail)]
        last = ceil(sum(slabs[:-1]) / 512)
        # Finish the penultimate slab in the minimum number of commands.
        # Compare uniform bursts with gate and up boundaries as release points.
        for first, second in ((256, 512), (194, 387), (194, 450)):
            if last <= second:
                continue
            yield Choice((first, second - first, last - second, 581 - last), tail)


def fitted(receipt):
    """Equal weight to prefix, center and tail in each verified K144/K160 pass."""
    x, y, gaps = [], [], []
    if (receipt["mode"] != "image_c" or not receipt["timing_usable"]
            or Counter((c["source"], c["k"]) for c in receipt["cases"])
            != Counter({(s, k): 2 for s in "abcdef" for k in (144, 160)})):
        raise ValueError("expected six mirrored K144/K160 windows")
    for case in receipt["cases"]:
        trace = case["trace"]
        jobs = trace["jobs"]
        if len(jobs) != 10 or trace["lost"] or trace["problems"] or case["tail"] != 400-case["k"]:
            raise ValueError("invalid isolated service history")
        dat = [j["dat_ns"] / 1000 for j in jobs]
        x.extend((case["k"], 256, case["tail"]))
        y.extend((dat[0], mean(dat[1:-1]), dat[-1]))
        gaps.extend(j["gap_ns"] / 1000 for j in jobs[1:])
    slope, intercept = linear_regression(x, y)
    return dict(rate=512 / slope, command_us=intercept, gap_us=median(gaps))


def policy(prices, jobs):
    # Transfer .197 marginal staging price and .298 effective poll intervals.
    return EarlySD(2, SD_BYTES, retry_us=50, observe_us=350 * 1e6 / TICK_HZ,
                   visibility_us=200 * 1e6 / TICK_HZ, publish_us=(450 + 180 * jobs) * 1e6 / TICK_HZ,
                   **prices)


def project(tasks, choice, prices, start_slot=0):
    base, batches = staged_inputs(tasks, tail_tiles=choice.tail_tiles)
    last = {b.address_after: b.name for b in batches}
    page_costs, manifest = {}, []
    for i, batch in enumerate(batches):
        cuts = choice.sectors if last[batch.address_after] == batch.name else CONTROL
        ends = tuple(accumulate(n * 512 for n in cuts))
        batches[i] = replace(batch, job_ends=ends)
        slot = (start_slot + i) % 2
        address = STAGE + slot * SD_BYTES
        begin = 0
        for name, end in batch.readers:
            if (address + begin) // PI_PAGE_BYTES != (address + end - 1) // PI_PAGE_BYTES:
                page_costs[name] = ceil(PI_SETUP_US * TICK_HZ / 1e6)
            begin = end
        manifest.append(dict(name=batch.name, slot=slot, cart=address, sectors=cuts,
                             readers=batch.readers))
    base = [replace(t, ticks=t.ticks + page_costs[t.name]) if t.name in page_costs else t
            for t in base]
    program, leases, ready = early_issue(base, batches, policy(prices, len(CONTROL)))
    # Only lists with an extra command pay its additional staging work.
    extra = {b.name + ".post": len(b.job_ends) - len(CONTROL) for b in batches}
    program = [replace(t, ticks=t.ticks + 180 * extra[t.name]) if extra.get(t.name) else t
               for t in program]
    plan = schedule_tasks(program, RESOURCES)
    metrics = staging_metrics(base, plan, leases, ready)
    pi = [span for span in plan.spans if span.resources == ("pi",)]
    if any(a.end > b.start for a, b in zip(pi, pi[1:])):
        raise ValueError("PI order changed")
    metrics.update(elapsed_ticks=plan.makespan_ticks, elapsed_ms=plan.makespan_ticks * MS,
                   sd_ms=plan.resource_busy_ticks["sd"] * MS, cold_page_splits=len(page_costs),
                   empty_polls=sum(".empty." in span.name for span in plan.spans))
    return plan, metrics, manifest


def critical(plan):
    """Walk the realized last-finishing dependencies and capacity exclusions."""
    by_name = {s.name: s for s in plan.spans}
    release = {(r, s.end): s for s in plan.spans for r in s.resources if s.end > s.start}
    span = max(plan.spans, key=lambda s: s.end)
    totals = Counter()
    while True:
        kind = "control" if len(span.resources) > 1 else next(iter(span.resources), "visibility")
        totals[kind] += span.end - span.start
        if span.start == 0:
            break
        parents = [by_name[n] for n in span.dependencies]
        parents.extend(release[r, span.start] for r in span.resources if (r, span.start) in release)
        prior = max(parents, key=lambda s: s.end)
        totals["retry_slack"] += span.start - prior.end
        span = prior
    return dict(totals)


def routes(prompts, pins):
    steps = []
    for _, first, (history,) in holdout_routes(prompts, pins, (LAYOUT["rdram_cache_expert_bundles"],),
                                              policy="pin"):
        steps.extend(history[first:])
    if len(steps) != OBSERVED_STEPS:
        raise ValueError("need the full saved route history")
    return steps


def placement(prompts, pool, step=311):
    """Give Console logical bundle locations and the routed expert ID for each rank."""
    ram = LAYOUT["rdram_cache_expert_bundles"]
    for case, ranked in holdout_rankings(prompts):
        if step >= case["generated_tokens"]:
            step -= case["generated_tokens"]
            continue
        cart = []
        for i, key in enumerate(ranked[ram:ram + CAPS[pool]]):
            offset = (PIN_BASE + i * EXPERT_BYTES if i < LOW_PINS else
                      HIGH + (i - LOW_PINS) * EXPERT_BYTES)
            cart.append(dict(key=key, offset=offset))
        return dict(pool=pool, bundle_bytes=EXPERT_BYTES, stage_bytes=SD_BYTES,
                    cart=cart, rdram=ranked[:ram],
                    top4=case["routes"][case["prompt_tokens"] - 1 + step])
    raise ValueError("missing step")


def timeline(plan, manifest, prices, layout=None):
    # Export resource-free timing edges too, so every dependency resolves.
    display = replace(plan, capacity={**plan.capacity, "fences": 1},
                      spans=tuple(s if s.resources else replace(s, resources=("fences",))
                                  for s in plan.spans))
    trace = chrome_trace(display, TICK_HZ, "Think c128 selected isolated-service sensitivity")
    trace["metadata"].update(refills=manifest, prices=prices, step=311, placement=layout)
    return trace


def transfer(panel, prices, choices):
    """Cache exact router-to-router segments. The router consumes both PI buffers."""
    hot = ("cart",) * 4
    prefix, _ = decode_tasks(128, 8, [hot] * LAYERS, "concurrent")
    initial = next(i for i, t in enumerate(prefix) if t.name == "L00.router")
    startup = schedule_tasks(prefix[:initial + 1], RESOURCES).makespan_ticks

    @lru_cache(None)
    def segment(group, final, start_slot, choice):
        layer = LAYERS - 1 if final else 0
        rows = [hot] * LAYERS
        rows[layer] = group
        tasks, _ = decode_tasks(128, 8, rows, "concurrent", tail_tiles=choice.tail_tiles)
        begin = next(i for i, t in enumerate(tasks) if t.name == f"L{layer:02}.router")
        end = len(tasks) if final else next(i for i, t in enumerate(tasks) if t.name == "L01.router") + 1
        names = {t.name for t in tasks[begin:end]}
        # Retain the router completion event. Tick handles zero-time fences
        # in a later issue pass, which could let the first PI beat the post.
        router = replace(tasks[begin], depends_on=())
        section = [router]
        section.extend(replace(t, depends_on=tuple(d for d in t.depends_on if d in names))
                       for t in tasks[begin + 1:end])
        return project(section, choice, prices, start_slot)[0].makespan_ticks - router.ticks

    def elapsed(rows, choice):
        total, slot = startup, 0
        for layer, group in enumerate(rows):
            # Local sources execute before misses, in their original relative order.
            sources = tuple(sorted(group, key=lambda s: s == "sd"))
            total += segment(sources, layer == LAYERS - 1, slot, choice)
            slot = (slot + group.count("sd")) % 2
        return total

    results = {}
    for name, steps in panel.items():
        outcomes = [[elapsed(step, choice) for step in steps] for choice in choices]
        # Cross-check segment composition at both ends of each static layout.
        for choice, ticks in zip(choices, outcomes, strict=True):
            for index in (0, 311, len(steps) - 1):
                tasks, _ = decode_tasks(128, 8, steps[index], "concurrent", tail_tiles=choice.tail_tiles)
                if project(tasks, choice, prices)[0].makespan_ticks != ticks[index]:
                    raise ValueError("router cut changed the full schedule")
        sample = [i for i in range(len(steps)) if i != 311]
        control, selected = outcomes
        diff = [(selected[i] - control[i]) * MS for i in sample]
        results[name] = dict(control_ticks=control, selected_ticks=selected, held_out=len(sample),
                             control_mean_ms=mean(control[i] for i in sample) * MS,
                             selected_mean_ms=mean(selected[i] for i in sample) * MS,
                             delta_ms=mean(diff), p95_delta_ms=sorted(diff)[ceil(.95 * len(diff))-1],
                             faster=sum(d < 0 for d in diff), slower=sum(d > 0 for d in diff),
                             worst_ms=max(diff))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("isolated", type=Path)
    parser.add_argument("--routes", help="recorded router.json or -")
    parser.add_argument("--timeline", type=Path)
    parser.add_argument("--replay", type=Path, help="replay only the saved winner from search.json")
    parser.add_argument("--pool", choices=("full_usb", "bounded_usb"), default="bounded_usb")
    args = parser.parse_args()
    saved, original = recorded_tasks(json.loads(args.trace.read_text()))
    laws = {"observed": dict(rate=10.3, command_us=0, gap_us=0),
            "isolated": fitted(json.loads(args.isolated.read_text()))}
    names = {t.name for t in saved}
    sample = [["sd" if f"L{i:02}.expert{j}.sd" in names else
               "cart" if f"L{i:02}.expert{j}.gate.0.pi" in names else "rdram"
               for j in range(4)] for i in range(LAYERS)]
    if decode_tasks(128, 8, sample, "concurrent")[0] != saved:
        raise ValueError("recorded step differs from the regenerated token")
    if args.routes:
        with sys.stdin if args.routes == "-" else open(args.routes) as source:
            prompts = [dict(id=r["id"], prompt_tokens=r["prompt_tokens"],
                            generated_tokens=r["generated_tokens"], routes=r["top4"])
                       for r in json.load(source)["records"]]
        panel = {name: routes(prompts, n) for name, n in CAPS.items()}
        if panel["reference"][311] != sample:
            raise ValueError("recorded source sequence mismatch")
    if args.replay:
        if not args.routes or not args.timeline:
            parser.error("--replay needs --routes and --timeline")
        result = json.loads(args.replay.read_text())
        selected = Choice(**result["selected"])
        tasks, _ = decode_tasks(128, 8, panel[args.pool][311], "concurrent",
                                tail_tiles=selected.tail_tiles)
        plan, metrics, manifest = project(tasks, selected, laws["isolated"])
        expected = result["transfer"]["isolated"][args.pool]["selected_ticks"][311]
        if plan.makespan_ticks != expected:
            raise ValueError("saved schedule differs from single-token replay")
        trace = timeline(plan, manifest, laws["isolated"], placement(prompts, args.pool))
        args.timeline.write_text(json.dumps(trace) + "\n")
        print(json.dumps(metrics))
        return
    report = dict(reference_ticks=original.makespan_ticks, prices=laws, results=[])
    best = None
    for choice in candidates():
        tasks = saved if not choice.tail_tiles else decode_tasks(
            128, 8, sample, "concurrent", tail_tiles=choice.tail_tiles)[0]
        result = dict(choice=asdict(choice))
        for name, prices in laws.items():
            plan, result[name], manifest = project(tasks, choice, prices)
            result[name]["path_ticks"] = critical(plan)
            if name == "isolated" and (best is None or plan.makespan_ticks < best[0]):
                best = plan.makespan_ticks, choice, plan, manifest
        report["results"].append(result)
    _, selected, plan, manifest = best
    report["selected"] = asdict(selected)
    report["refills"] = manifest
    if args.timeline:
        trace = timeline(plan, manifest, laws["isolated"])
        args.timeline.write_text(json.dumps(trace) + "\n")
    if args.routes:
        report["pin_counts"] = CAPS
        report["transfer"] = {name: transfer(panel, prices, [Choice(), selected])
                              for name, prices in laws.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
