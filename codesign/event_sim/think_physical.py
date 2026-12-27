"""Replay the frozen public Think c128 cuts with matched Image C SD service."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys

from .cart_regions import PAGE, RESUME, SAVE, USB
from .cart_schedule import RESOURCES, early_issue, staging_metrics
from .projection_tick import PI_SETUP_US, TICK_HZ
from .resource_dag import schedule_tasks
from .sc64_tail.bank_score import ARMS, check_capture, plan as bench_plan
from .tinybrain_search import CAPS, CONTROL, LAYOUT, MS, PIN_BASE, STAGE, policy, timeline
from .tinybrain_staging import recorded_tasks, staged_inputs
from .tinybrain_tick import (
    ATTENTION, EXPERT, EXPERT_BYTES, LAYERS, MIB, NORM_BYTES, REVISION, ROUTER_BYTES,
    SD_BYTES, VOCAB, WIDTH, decode_tasks, holdout_rankings,
)

SELECTED = (194, 193, 121, 73)
STEP = 311
ROW_BYTES = WIDTH + 4
PAGE_TICKS = ceil(PI_SETUP_US * TICK_HZ / 1e6)
POOLS = ("full_usb", "bounded_usb")


@dataclass(frozen=True)
class Job:
    span_ns: float
    gap_ns: float


def matched_profiles(capture, score):
    """Extract 12 positional groups per arm, retaining both DAT and DMA edges."""
    check_capture(capture)
    if ([case["case"] for case in capture["cases"]] != list(ARMS)
            or [row["case"] for row in score["runs"]] != list(ARMS)
            or score["release_points_sectors"] != list(accumulate(SELECTED))):
        raise ValueError("expected the scored eight-arm mirror and Think boundaries")
    profiles = {}
    for case, scored in zip(capture["cases"], score["runs"], strict=True):
        name, layout, trace = case["case"], case["layout"], case["trace"]
        parts = int(name[1])
        jobs = trace["jobs"]
        dat, dma = (trace[edge]["pulses_ns"] for edge in ("dat", "dma"))
        sectors = bench_plan(parts)
        if (trace["lost"] or trace["full"] or trace["problems"]
                or layout["bank"] != (2 if name[0] == "d" else 0)
                or layout["jobs"] != len(sectors) or layout["sectors_per_window"] * 3 != sectors
                or [j["job"] for j in jobs] != list(range(len(sectors)))):
            raise ValueError(f"invalid matched trace {name}")
        raw = []
        last = None
        for job, a, b, dat_ms in zip(jobs, dat, dma, scored["job_dat"], strict=True):
            start, end = min(a[0], b[0]), max(a[1], b[1])
            gap = 0 if last is None else start - last
            if (gap < 0 or (job["gap_ns"] or 0) != gap or
                    (a[1] - a[0], b[1] - b[0]) != (job["dat_ns"], job["dma_ns"]) or
                    abs(dat_ms * 1e6 - job["dat_ns"]) > 1e-6):
                raise ValueError(f"raw edge accounting changed in {name}")
            raw.append(Job(end - start, gap))
            last = end
        stride = 4 * parts + 1
        profiles[name] = tuple(
            tuple(raw[start:start + parts]) for w in range(3) for g in range(4)
            for start in (w * stride + g * parts,)
        )
    return profiles


def pool_profile(profiles, names):
    """Pool only identical SD job positions across chosen matched passes."""
    return tuple(tuple(Job(mean(j.span_ns for j in jobs), mean(j.gap_ns for j in jobs))
                       for jobs in zip(*groups, strict=True))
                 for groups in zip(*(profiles[n] for n in names), strict=True))


def page_splits(address, size):
    if address < 0 or size <= 0:
        raise ValueError("invalid PI interval")
    return (address + size - 1) // PAGE - address // PAGE


def region_map(pool):
    """Fixed SDRAM reservations and exact packed bounds for the pinned model."""
    if pool not in POOLS:
        raise ValueError("expected a physical USB budget")
    pins = CAPS[pool]
    low = CAPS["full_usb"]
    regions = {
        "rom": (0, MIB),
        "norm": (MIB, MIB + NORM_BYTES),
        "head": (MIB + NORM_BYTES, MIB + NORM_BYTES + VOCAB * ROW_BYTES),
        "body": (MIB + NORM_BYTES + VOCAB * ROW_BYTES, PIN_BASE),
        "cart_low": (PIN_BASE, PIN_BASE + low * EXPERT_BYTES),
        "stage0": (STAGE, STAGE + SD_BYTES),
        "stage1": (STAGE + SD_BYTES, USB),
        "usb": (USB, RESUME if pool == "bounded_usb" else SAVE),
        "save_shadow": (SAVE, 64 * MIB),
    }
    if pool == "bounded_usb":
        regions["cart_upper"] = (RESUME, RESUME + (pins - low) * EXPERT_BYTES)
    ordered = sorted(regions.values())
    rdram = (LAYOUT["rdram_without_expert_cache_bytes"]
             + LAYOUT["rdram_cache_expert_bundles"] * EXPERT_BYTES)
    if any(a > b for a, b in ordered) or any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("overlapping cart reservations")
    if STAGE % 512 or SD_BYTES % 512 or 2 * len(SELECTED) > 63 or rdram > 8 * MIB:
        raise ValueError("infeasible staging or RDRAM budget")
    return dict(regions=regions, pins=pins, rdram_bytes=rdram, rdram_free=8 * MIB - rdram,
                low_free=STAGE - regions["cart_low"][1],
                upper_free=SAVE - regions["cart_upper"][1] if pool == "bounded_usb" else 0)


def cart_offsets(ranked, pool):
    ram = LAYOUT["rdram_cache_expert_bundles"]
    low = CAPS["full_usb"]
    return {key: PIN_BASE + i * EXPERT_BYTES if i < low else RESUME + (i-low) * EXPERT_BYTES
            for i, key in enumerate(ranked[ram:ram + CAPS[pool]])}


@lru_cache(maxsize=2)
def fixed_pi(pool):
    """Pack the tied vocabulary table then each layer's Q/K/V/O and router."""
    regions = region_map(pool)["regions"]
    head = regions["head"][0]
    pi = {f"head.{i:03}.pi": (head + i * 128 * ROW_BYTES, 128 * ROW_BYTES, "head")
          for i in range(VOCAB // 128)}
    address = regions["body"][0]
    for layer in range(LAYERS):
        for matrix in ATTENTION:
            for i, (size, _) in enumerate(matrix.slabs()):
                pi[f"L{layer:02}.{matrix.name}.{i}.pi"] = address, size, "body"
                address += size
        for i in range(2):
            pi[f"L{layer:02}.router.{i}.pi"] = address, ROUTER_BYTES // 2, "body"
            address += ROUTER_BYTES // 2
    if address != PIN_BASE:
        raise ValueError("fixed PI packing differs from the accepted resident budget")
    return pi


def priced_tasks(tasks, routes, token_id, cart, pool):
    """Charge additional setup on each 128 KiB crossing, preserving the PI chain."""
    if type(token_id) is not int or not 0 <= token_id < VOCAB:
        raise ValueError("expected a vocabulary row ID")
    pi = fixed_pi(pool).copy()
    # Preserve the accepted 4104-byte embed proxy's base cost. Use the actual
    # tied-table row only to determine whether its footprint crosses a page.
    pi["embed.pi"] = (region_map(pool)["regions"]["head"][0] + token_id * ROW_BYTES,
                      ROW_BYTES, "embed")
    for layer, experts in enumerate(routes):
        for rank, expert in enumerate(experts):
            key = layer, expert
            prefix = f"L{layer:02}.expert{rank}"
            if key not in cart:
                continue
            address = cart[key]
            for matrix in EXPERT:
                for slab, (size, _) in enumerate(matrix.slabs()):
                    pi[f"{prefix}.{matrix.name}.{slab}.pi"] = address, size, "hot"
                    address += size
    _, batches = staged_inputs(tasks)
    for ordinal, batch in enumerate(batches):
        address = STAGE + (ordinal % 2) * SD_BYTES
        start = 0
        for reader, end in batch.readers:
            pi[reader] = address + start, end - start, "cold"
            start = end
    if set(pi) != {t.name for t in tasks if t.resources == ("pi",)}:
        raise ValueError("PI address map differs from the Think graph")
    counts = Counter({kind: 0 for kind in ("body", "head", "embed", "hot", "cold")})
    costs = {}
    for name, (address, size, kind) in pi.items():
        splits = page_splits(address, size)
        costs[name] = splits * PAGE_TICKS
        counts[kind] += splits
    return tuple(replace(t, ticks=t.ticks + costs[t.name]) if costs.get(t.name) else t for t in tasks), counts, pi


@dataclass(frozen=True)
class Replay:
    control: tuple = ()
    selected: tuple = ()
    phase: int = 0
    visibility_ticks: int = 200
    jump_us: float = 0
    extra_selected_us: float = 0
    fixed_position: bool = False


def lower(tasks, selected, replay, ordinal=0, prices=None):
    """Reprice SD jobs while retaining router, slot, PI-idle post and HEAD edges."""
    base, batches = staged_inputs(tasks)
    last = {batch.address_after: batch.name for batch in batches}
    measures = {}
    extra = {}
    manifest = []
    for i, batch in enumerate(batches):
        split = selected and batch.name == last[batch.address_after]
        cuts = SELECTED if split else CONTROL
        ends = tuple(accumulate(n * 512 for n in cuts))
        batches[i] = replace(batch, job_ends=ends)
        serial = ordinal + i
        position = (replay.phase + (0 if replay.fixed_position else serial)) % 12
        if replay.control:
            group = (replay.selected if split else replay.control)[position]
            for j, (end, job) in enumerate(zip(ends, group, strict=True)):
                name = f"{batch.name}.sd.{end}"
                launch = (replay.jump_us + (replay.extra_selected_us if split else 0)) if j == 0 else 0
                measures[name] = ceil((job.span_ns / 1000 + launch) * TICK_HZ / 1e6)
                measures[name + ".gap"] = ceil(job.gap_ns * TICK_HZ / 1e9)
        extra[batch.name + ".post"] = 180 * (len(cuts) - len(CONTROL))
        manifest.append(dict(name=batch.name, slot=serial % 2, cart=STAGE + serial % 2 * SD_BYTES,
                             sectors=cuts, readers=batch.readers, matched_position=position))
    # A positive placeholder gap emits the same fence structure as the isolated
    # model. With measured inputs its duration comes from the matched raw gaps.
    law = prices if prices is not None else dict(rate=1, command_us=0, gap_us=1)
    p = replace(policy(law, len(CONTROL)), visibility_us=replay.visibility_ticks * 1e6 / TICK_HZ)
    program, leases, ready = early_issue(base, batches, p)
    program = [replace(t, ticks=measures.get(t.name, t.ticks) + extra.get(t.name, 0))
               if t.name in measures or extra.get(t.name) else t for t in program]
    return program, base, leases, ready, manifest


def project(tasks, selected, replay, prices=None):
    """Return a complete plan and release metrics for one addressed token."""
    work, base, leases, ready, manifest = lower(tasks, selected, replay, prices=prices)
    plan = schedule_tasks(work, RESOURCES)
    metrics = staging_metrics(base, plan, leases, ready)
    spans = {span.name: span for span in plan.spans}
    release = {name: dict(raw=spans[head.replace(".head.", ".sd.")].end,
                          head_start=spans[head].start, head=spans[head].end,
                          pi=spans[name].start)
               for name, head in ready.items()}
    pi_order = [s.name for s in plan.spans if s.resources == ("pi",)]
    if (pi_order != [t.name for t in base if t.resources == ("pi",)]
            or any(spans[a].end > spans[b].start for a, b in zip(pi_order, pi_order[1:]))
            or any(r["raw"] + replay.visibility_ticks > r["head_start"]
                   or r["head"] > r["pi"] for r in release.values())):
        raise ValueError("illegal PI or HEAD schedule")
    metrics.update(wall_ticks=plan.makespan_ticks, sd_ticks=plan.resource_busy_ticks["sd"],
                   failed_polls=sum(".empty." in s.name for s in plan.spans), releases=release)
    return plan, metrics, manifest


def router_sections(tasks):
    """Keep real router duration, then cut only at its completion as in the saved replay."""
    starts = [i for i, t in enumerate(tasks) if t.name.endswith(".router")]
    yield tasks[:starts[0]+1], 0, 0
    ordinal = 0
    for begin, end in zip(starts, [*starts[1:], len(tasks)-1], strict=True):
        block = tasks[begin:end+1]
        names = {t.name for t in block}
        section = tuple(replace(t, depends_on=tuple(d for d in t.depends_on if d in names))
                        if any(d not in names for d in t.depends_on) else t for t in block)
        yield section, ordinal, tasks[begin].ticks
        ordinal += sum(t.resources == ("sd",) for t in block)


@lru_cache(maxsize=8192)
def section_ticks(tasks, selected, control, chosen, phase, visibility, jump, extra, fixed, law):
    replay = Replay(control, chosen, phase, visibility, jump, extra, fixed)
    work = lower(tasks, selected, replay, prices=dict(law) if law else None)[0]
    return schedule_tasks(work, RESOURCES).makespan_ticks


def replay_sections(sections, selected, replay, prices=None):
    law = tuple(prices.items()) if prices is not None else ()
    return sum(section_ticks(block, selected, replay.control, replay.selected,
                             (replay.phase + (0 if replay.fixed_position else serial)) % 12
                             if replay.control else 0,
                             replay.visibility_ticks, replay.jump_us,
                             replay.extra_selected_us if selected else 0, replay.fixed_position, law) - start
               for block, serial, start in sections)


def panel_inputs(router, pool, *, with_addresses=False):
    if Path(router["snapshot"]).name != REVISION:
        raise ValueError("expected public Think b451338e")
    cases = [dict(record, routes=record["top4"]) for record in router["records"]]
    ram = LAYOUT["rdram_cache_expert_bundles"]
    for case, ranked in holdout_rankings(cases):
        cart = cart_offsets(ranked, pool)
        hot = set(ranked[:ram])
        first = case["prompt_tokens"] - 1
        end = first + case["generated_tokens"]
        for routes, token in zip(case["routes"][first:end], case["token_ids"][first:end], strict=True):
            groups = [["rdram" if (layer, e) in hot else "cart" if (layer, e) in cart else "sd"
                       for e in experts] for layer, experts in enumerate(routes)]
            tasks, _ = decode_tasks(128, 8, groups, "concurrent")
            priced, splits, addresses = priced_tasks(tasks, routes, token, cart, pool)
            yield case["id"], tasks, priced, splits, addresses if with_addresses else None


def summarize(pairs):
    control, selected = zip(*pairs, strict=True)
    delta = [(b-a) * MS for a, b in pairs]
    return dict(n=len(pairs), control_ms=mean(control) * MS, selected_ms=mean(selected) * MS,
                delta_ms=mean(delta), p95_delta_ms=sorted(delta)[ceil(.95 * len(delta))-1],
                min_delta_ms=min(delta), max_delta_ms=max(delta),
                faster=sum(d < 0 for d in delta), slower=sum(d > 0 for d in delta))


def compare(router, prior, profiles, output=None):
    if tuple(prior["selected"]["sectors"]) != SELECTED or prior["selected"]["tail_tiles"] is not None:
        raise ValueError("expected the frozen four cuts without arithmetic changes")
    pooled = Replay(pool_profile(profiles, [n for n in ARMS if n[1] == "3"]),
                    pool_profile(profiles, [n for n in ARMS if n[1] == "4"]))
    report = dict(revision=REVISION, step=STEP, pools={})
    for pool in POOLS:
        rows = []
        laws = prior["prices"]
        backups = {}
        phase = 0
        for index, (prompt, _, priced, splits, addresses) in enumerate(panel_inputs(
                router, pool, with_addresses=True)):
            sections = tuple(router_sections(priced))
            models = {
                "matched": (pooled, None),
                "matched_continuous_phase": (replace(pooled, phase=phase), None),
                "isolated_full_pages": (Replay(), laws["isolated"]),
                "10_3_full_pages": (Replay(), laws["observed"]),
            }
            phase = (phase + sum(t.resources == ("sd",) for t in priced)) % 12
            result = {name: tuple(replay_sections(sections, s, replay, price) for s in (False, True))
                      for name, (replay, price) in models.items()}
            for law, name in (("isolated", "isolated_saved"), ("observed", "10_3_saved")):
                baseline = prior["transfer"][law][pool]
                result[name] = tuple(baseline[key][index] for key in ("control_ticks", "selected_ticks"))
            rows.append(dict(prompt=prompt, splits=dict(splits), ticks=result))
            if index in (0, STEP, len(prior["transfer"]["isolated"][pool]["control_ticks"]) - 1):
                for name, (replay, price) in models.items():
                    full = tuple(project(priced, s, replay, price) for s in (False, True))
                    if tuple(x[0].makespan_ticks for x in full) != result[name]:
                        raise ValueError(f"segmented replay changed {name}, {pool}, step {index}")
                    if index == STEP and name == "matched":
                        backups = dict(tasks=priced, addresses=addresses, full=full)
        if len(rows) != 395:
            raise ValueError("expected 311 and all 394 frozen Think comparisons")
        frozen = [row for i, row in enumerate(rows) if i != STEP]
        summary = {name: summarize([r["ticks"][name] for r in frozen]) for name in rows[0]["ticks"]}
        by_prompt = {prompt: summarize([r["ticks"]["matched"] for r in frozen if r["prompt"] == prompt])
                     for prompt in dict.fromkeys(r["prompt"] for r in frozen)}
        step = backups["tasks"]
        variants = {
            **{f"position_{i:02}": replace(pooled, phase=i, fixed_position=True) for i in range(12)},
            **{f"{a}_{b}": Replay(profiles[a], profiles[b])
               for a, b in zip(("s3_0", "d3_1", "s3_7", "d3_6"),
                               ("s4_3", "d4_2", "s4_4", "d4_5"), strict=True)},
            "repeat_phase_6": replace(pooled, phase=6),
            "extra_visibility_50us": replace(pooled, visibility_ticks=ceil(50 * TICK_HZ / 1e6)),
            "jump_250us": replace(pooled, jump_us=250),
            "jump_1ms": replace(pooled, jump_us=1000),
            "four_cut_extra_1ms": replace(pooled, extra_selected_us=1000),
            "four_cut_extra_2ms": replace(pooled, extra_selected_us=2000),
        }
        sensitivity = {name: tuple(project(step, s, replay)[0].makespan_ticks for s in (False, True))
                       for name, replay in variants.items()}
        for selected, (plan, _, manifest) in enumerate(backups["full"]):
            if output is not None:
                trace = timeline(plan, manifest, dict(service="matched DAT/DMA, demand HEAD"),
                                 region_map(pool))
                trace["metadata"].update(revision=REVISION, pool=pool, selected=bool(selected),
                                         pi_intervals=backups["addresses"])
                next(e for e in trace["traceEvents"] if e["ph"] == "M"
                     and e["name"] == "process_name")["args"]["name"] = (
                    f"Think 311 {pool} {'four-cut' if selected else 'three-cut'} matched service")
                (output / f"{pool}-{'selected' if selected else 'control'}.trace.json").write_text(
                    json.dumps(trace) + "\n")
        report["pools"][pool] = dict(placement=region_map(pool), step=rows[STEP],
                                     remaining=summary, prompts=by_prompt, sensitivity=sensitivity,
                                     metrics=[x[1] for x in backups["full"]], rows=rows)
        section_ticks.cache_clear()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("score", type=Path)
    parser.add_argument("--routes", required=True, help="public router.json or -")
    parser.add_argument("--timeline-dir", type=Path)
    args = parser.parse_args()
    if args.routes == "-":
        router = json.load(sys.stdin)
    else:
        router = json.loads(Path(args.routes).read_text())
    saved, _ = recorded_tasks(json.loads(args.trace.read_text()))
    for i, (_, tasks, _, _, _) in enumerate(panel_inputs(router, "bounded_usb")):
        if i == STEP:
            if list(tasks) != saved:
                raise ValueError("frozen step 311 changed")
            break
    prior, capture, score = (json.loads(file.read_text()) for file in (args.prior, args.capture, args.score))
    print(json.dumps(compare(router, prior, matched_profiles(capture, score), args.timeline_dir), indent=2))


if __name__ == "__main__":
    main()
