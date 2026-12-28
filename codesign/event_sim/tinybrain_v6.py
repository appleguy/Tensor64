"""Tick decode replay for the 12 x 24-expert v6 port.

Run python -m codesign.event_sim.tinybrain_v6 bram.tsv [probe.tsv ...] --deep
from the repository root. Direct uses the linked blocking CPU loop. All
staged paths require new RSP kernels and a sector-aligned expert layout.
"""
import argparse
import json
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from math import ceil
from statistics import mean

from ..planner import route_cache
from .projection_tick import TICK_HZ, PI_MB_S, PI_SETUP_US, W8_MMAC_S
from . import image_c_sd, q8_head_band, q8_head_overlap, q8_head_padded
from .resource_dag import Task, schedule_tasks
from .v6_trace import compare, direct_stats, read_trace

LAYERS, TOP, WIDTH = 12, 4, 768
CONSOLE_CONTEXT = 128
LINKED_CONTEXT = 384
KV_BYTES_PER_POSITION = LAYERS * 2 * 4 * 64 * 2
HEAD = WIDTH * 32000 * 34 // 32
ATTN = LAYERS * WIDTH * 2048 * 34 // 32
FIXED = HEAD + ATTN
SMALL = 4 * WIDTH * (25 + LAYERS * 24)
MIB = 1 << 20
CAP = dict.fromkeys(("sd", "pi", "cart", "cpu", "rsp"), 1)
# MB/s and us. Serial SD uses the isolated bulk slope as an extrapolation.
# Only the experimental path has distinct SD and PI resources.
LINKS = {"stock": (19.46, 22.17, 204, True),
         "tuned": (PI_MB_S, 22.17, 204, True),
         "image_c": (51.5, 131072/12600, 0, False)}


def footprint(bits, stages, *, context=CONSOLE_CONTEXT):
    """Two PI bands and FP16 KV. Pass context=384 to reproduce linked-era budgets."""
    if type(context) is not int or not 1 <= context <= LINKED_CONTEXT:
        raise ValueError("context outside the footprint model")
    if stages < 1 or len(bits) != 3 or any(b not in (4, 5, 6, 7, 8) for b in bits):
        raise ValueError("invalid staging or precision")
    bundle = sum(768*512//32*(2+4*b) for b in bits)
    slots = (64*MIB - MIB - FIXED) // bundle - stages
    # Linked 384-context image includes the first band. Keep router/norm in RAM.
    ram = (0x5a9288 + MIB + SMALL + 128*768*34//32
           - (LINKED_CONTEXT-context)*KV_BYTES_PER_POSITION)
    if slots < 0 or ram > 8*MIB:
        raise ValueError("infeasible memory placement")
    return dict(slots=slots, stages=stages, bundle=bundle,
                cart_bytes=MIB+FIXED+(slots+stages)*bundle, rdram_bytes=ram,
                pi_bytes=FIXED+48*bundle+816, fixed_pi_bytes=FIXED)


class Phase:
    """Branch-free segment between causal barriers. No speculative fetch."""
    def __init__(self, link, mmac, cold_transport=None, *, slots=2):
        self.pi, self.sd, self.setup, self.serial = LINKS[link]
        self.mmac = mmac
        self.slots = slots
        self.cold_transport = cold_transport
        self.tasks, self.buffers = [], []
        self.cart = ("cart",) if self.serial else ()

    def add(self, name, us, resources, *parents):
        return self.add_ticks(name, ceil(us*TICK_HZ/1e6), resources, *parents)

    def add_ticks(self, name, ticks, resources, *parents):
        self.tasks.append(Task(name, ticks, resources,
                               tuple(dict.fromkeys(p for p in parents if p))))
        return name

    def matrix(self, name, rows, columns, bits, data, ready=None, *, cold=None, tile_rows=64):
        # At most 64 KiB per DMA. Each RDRAM band stays live to the end of
        # its consumer. Q6/Q7 model the same math throughput as Q8 unless
        # a slower rate is supplied. No measured unpack implementation.
        for i in range(0, rows, tile_rows):
            label = f"{name}.{i}"
            work = min(tile_rows, rows-i)*columns
            size = work//32*(2+4*bits)
            wait = self.buffers[-self.slots] if len(self.buffers) >= self.slots else None
            measured_consume = cold is not None and isinstance(self.cold_transport, image_c_sd.ConsumedExpertReplay)
            if cold is None:
                fetched = self.add(label+".pi", PI_SETUP_US+size/self.pi,
                                   ("pi",)+self.cart, ready, wait, self.last_pi)
            else:
                origin, first_band = cold
                band = first_band + i//64
                delay, bursts = self.cold_transport.band(band)
                head = self.add_ticks(label+".head", delay, (), origin)
                parents = (head, wait, self.last_pi)
                if measured_consume and not self.cold_transport.prefetch:
                    parents += (data,)
                for part, cost in enumerate(bursts):
                    suffix = ".pi" if part + 1 == len(bursts) else f".pi.part{part}"
                    fetched = self.add_ticks(label+suffix, cost, ("pi",), *parents)
                    parents = (fetched,)
            self.last_pi = fetched
            if measured_consume:
                resources = ("cpu", "rsp") if self.cold_transport.prefetch else ("cpu", "rsp", "pi")
                data = self.add_ticks(label+".dot", self.cold_transport.consumer_ticks[band],
                                      resources, data, fetched)
            else:
                data = self.add(label+".dot", work/self.mmac, ("rsp",), data, fetched)
            self.buffers.append(data)
        return data

    last_pi = None

    def finish(self):
        return schedule_tasks(self.tasks, CAP)


@lru_cache(None)
def experts(bits, stages, link, mmac, misses, *, cold_transport=None):
    """One routed layer. Hot work first, cold SD live through final PI."""
    if not 0 <= misses <= TOP:
        raise ValueError("expected 0..4 misses")
    if cold_transport is not None and (bits, stages, link) != ((8, 8, 8), 1, "image_c"):
        raise ValueError("observed transport supports image C Q8 with one cart staging slot")
    size = footprint(bits, stages)["bundle"]
    phase = Phase(link, mmac, cold_transport)
    # Begin after the router. Each SD refill can issue while RSP is busy.
    # Register drains first for serial cart arbitration, avoiding a queue
    # of refills starving ready PI drains.
    done, drains = None, []
    for rank in range(TOP):
        cold = rank - (TOP - misses)
        name = f"bundle{rank}"
        ready = name+".sd" if cold >= 0 else None
        transport = cold >= 0 and cold_transport is not None
        if transport:
            ready = None
            origin = phase.add_ticks(name+".case_origin", 0, (), drains[-1] if drains else None)
        done = phase.matrix(name+".gate", 512, 768, bits[0], done, ready,
                            cold=(origin, 0) if transport else None)
        done = phase.matrix(name+".up", 512, 768, bits[1], done, ready,
                            cold=(origin, 8) if transport else None)
        done = phase.add(name+".silu", 94, ("cpu",), done)
        done = phase.matrix(name+".down", 768, 512, bits[2], done, ready,
                            cold=(origin, 16) if transport else None)
        if cold >= 0:
            drains.append(phase.last_pi)
    for i in range(misses if cold_transport is None else 0):
        name = f"bundle{TOP-misses+i}.sd"
        previous = f"bundle{TOP-misses+i-1}.sd" if i else None
        release = drains[i-stages] if i >= stages else None
        phase.add(name, size/phase.sd+phase.setup, ("sd",)+phase.cart, previous, release)
    phase.add("combine_in_original_order", 320+160, ("cpu",), done)
    return phase.finish()


@lru_cache(None)
def body_plan(context, link, mmac, *, slots=2, tile_rows=64):
    """One layer's host, PI and RSP calendar up through router availability."""
    if not 1 <= context <= 384:
        raise ValueError("linked context is 384")
    if slots < 2 or tile_rows not in (32, 64, 128):
        raise ValueError("unsupported body staging geometry")
    p = Phase(link, mmac, slots=slots)
    norm = p.add("norm", 215, ("cpu",))
    qkv = p.matrix("qkv", 1280, WIDTH, 8, norm, tile_rows=tile_rows)
    rotary = p.add("rope_and_kv", 180, ("cpu",), qkv)
    qk = p.add("qk", WIDTH*context/14.804, ("rsp",), rotary)
    soft = p.add("softmax", 24+2*context, ("cpu",), qk)
    av = p.add("av", WIDTH*context/18.102, ("rsp",), soft)
    out = p.matrix("out", WIDTH, WIDTH, 8, av, tile_rows=tile_rows)
    norm2 = p.add("residual_norm", 160+215, ("cpu",), out)
    p.add("router", 2400, ("cpu",), norm2)
    return p.finish()


@lru_cache(None)
def fixed_body(context, link, mmac):
    return LAYERS*body_plan(context, link, mmac).makespan_ticks


@lru_cache(None)
def fixed(context, link, mmac):
    body = fixed_body(context, link, mmac)
    h = Phase(link, mmac)
    head = h.add("final_norm", 160, ("cpu",))
    head = h.matrix("logits", 32000, WIDTH, 8, head)
    h.add("argmax", 800, ("cpu",), head)
    # Embedding of this token precedes all the layers.
    lookup = ceil((PI_SETUP_US+816/h.pi)*TICK_HZ/1e6)
    return lookup + body + h.finish().makespan_ticks


def elapsed(row, bits, stages, link, context, mmac=W8_MMAC_S):
    if len(row) != LAYERS:
        raise ValueError("expected twelve routing barriers")
    ticks = fixed(context, link, mmac)
    for misses, count in Counter(row).items():
        ticks += count * experts(bits, stages, link, mmac, misses).makespan_ticks
    return ticks * 1000 / TICK_HZ


def policies(sequences, capacities, deep):
    """Fit on six complete prompts, score the seventh. No evaluation warmup."""
    for test, rows in sequences.items():
        train = [v for name, v in sequences.items() if name != test]
        if not train:
            raise ValueError("need at least two prompts")
        freq = route_cache.frequencies(train, LAYERS)
        plans = route_cache.fit(train, LAYERS, max(capacities)) if deep else None
        for slots in capacities:
            hot = route_cache.layout(freq, slots)
            cases = {"static": list(route_cache.replay(rows, hot)),
                     "lru": list(route_cache.global_lru(rows, slots))}
            if plans:
                cases["partition"] = list(route_cache.replay(rows, plans[slots]))
            yield test, slots, cases, route_cache.optimal_misses(rows, slots)


def solve(arm, bits, deep):
    sequences = {name: [p.layers for p in seq[1:]] for name, seq in arm.items()}
    spaces = [footprint(bits, n, context=LINKED_CONTEXT) for n in ((1, 2, 4) if deep else (1,))]
    samples = {s["slots"]: {} for s in spaces}
    for test, slots, cases, bound in policies(sequences, list(samples), deep):
        samples[slots][test] = (cases, bound)
    result = []
    for space in spaces:
        folds = samples[space["slots"]]
        for policy in next(iter(folds.values()))[0]:
            rows = [row for cases, _ in folds.values() for row in cases[policy]]
            stats = dict(space, policy=policy, steps=len(rows),
                         misses=mean(map(sum, rows)),
                         perfect_future_floor=sum(b for _, b in folds.values())/len(rows),
                         by_prompt={name: mean(map(sum, cases[policy]))
                                    for name, (cases, _) in folds.items()})
            stats["sd_bytes"] = stats["misses"] * space["bundle"]
            stats["hit_pct"] = 100*(1-stats["misses"]/48)
            for link in LINKS:
                stats[link] = {}
                for context in (128, 384):
                    times = sorted(elapsed(row, bits, space["stages"], link, context)
                                   for row in rows)
                    stats[link][str(context)] = dict(mean_ms=mean(times),
                        p95_ms=times[ceil(.95*len(times))-1])
            result.append(stats)
    return result


def compare_image_c_history(control, receipts, *, slots=None, fixed_ticks=None,
                            consumer_service=None, prefetch=False):
    """Pair full and per-band fences on each source HEAD trace and route history."""
    extent_summary = None
    if isinstance(receipts, dict):
        verified = receipts.get("result", receipts)
        if verified.get("mode") != "image_c" or verified.get("timing_usable") is not True:
            raise ValueError("expected a timing-usable image C extent comparison")
        extent_summary = verified["summary"]
        receipts = verified["cases"]
    bits = (8, 8, 8)
    if slots is None:
        slots = footprint(bits, 1)["slots"]
    sequences = {name: [p.layers for p in seq[1:]] for name, seq in control.items()}
    rows = {}
    for _, _, cases, _ in policies(sequences, (slots,), False):
        for policy, history in cases.items():
            rows.setdefault(policy, []).extend(history)
    if not rows or not all(rows.values()) or not receipts:
        raise ValueError("expected decode history and at least one benchmark receipt")
    if fixed_ticks is None:
        fixed_ticks = {context: fixed(context, "image_c", W8_MMAC_S) for context in (128, 384)}
    ms_per_tick = 1000 / TICK_HZ
    cases = []
    for receipt in receipts:
        ends = None
        if extent_summary is not None:
            geometry = receipt["geometry"]
            sectors = extent_summary[geometry]["sectors"]
            if (receipt["background_bytes"] != 0
                    or any(type(n) is not int or not 1 <= n <= 256 for n in sectors)):
                raise ValueError("expected sector spans from a zero-background extent trial")
            ends = tuple(accumulate(n * 512 for n in sectors))
        benchmark = image_c_sd.replay_benchmark_case(receipt, descriptor_ends=ends)
        observed = tuple(receipt["observed_ticks"])
        layer_ticks = {}
        for fence, full in (("full_bundle", True), ("per_band", False)):
            if consumer_service is None:
                transport = image_c_sd.ExpertReplay(observed, full, ends)
            else:
                consume, pi = consumer_service[receipt["case"]]
                transport = image_c_sd.ConsumedExpertReplay(observed, full, ends, consume, pi, prefetch)
            layer_ticks[fence] = [
                experts(bits, 1, "image_c", W8_MMAC_S, n,
                        cold_transport=transport).makespan_ticks for n in range(TOP + 1)
            ]
        first_band_head = image_c_sd.ExpertReplay(observed, False, ends).band(0)[0]
        result = dict(case=receipt["case"], background_bytes=receipt["background_bytes"],
                      first_band_head_ticks=first_band_head, bundle_head_ticks=observed[-1],
                      layer_ticks_by_misses=layer_ticks, locality={})
        if consumer_service is not None:
            result["cold_consumer_occupancy_count"] = sum(consume)
        if ends is not None:
            pi_replay = benchmark["conditional_pi_replay"]
            result.update(geometry=geometry, descriptor_end_bytes=ends,
                          conditional_source_policy_pi_wall_ticks=pi_replay["known_wall_ticks"],
                          conditional_source_policy_pi_tail_ticks=pi_replay["known_wall_ticks"] - observed[-1],
                          measured_source_policy_wall_ticks=receipt["total_count"],
                          measured_source_policy_first_pi_ticks=receipt["first_pi"],
                          measured_source_policy_first_band_ready_ticks=receipt["band_ready_ticks"][0])
        for policy, history in rows.items():
            full = [sum(layer_ticks["full_bundle"][misses] for misses in row) for row in history]
            band = [sum(layer_ticks["per_band"][misses] for misses in row) for row in history]
            saved = [a - b for a, b in zip(full, band, strict=True)]
            result["locality"][policy] = {
                "tokens": len(history),
                "mean_misses": mean(map(sum, history)),
                "mean_saved_ms": mean(saved) * ms_per_tick,
                "p95_saved_ms": sorted(saved)[ceil(.95 * len(saved)) - 1] * ms_per_tick,
                "mean_token_ms": {
                    context: {"full_bundle": (base + mean(full)) * ms_per_tick,
                              "per_band": (base + mean(band)) * ms_per_tick}
                    for context, base in fixed_ticks.items()
                },
            }
        cases.append(result)
    return dict(evidence="SIM-CONDITIONAL-ON-OBSERVED-HEAD", stages=1, slots=slots, cases=cases,
                limitations=[
                    "One independent case-relative HEAD trace reused per miss, serial cart staging.",
                    "No shared-card or policy-dependent observation feedback.",
                    "Source background affects only the observed HEAD stamps. No fixture background PI.",
                    "Page-split PI uses the existing tuned rate and setup proxy.",
                ])


def dense_cart_placement(*, bounded_usb=False):
    """Construct candidate SDRAM spans using the v6 boot allowance."""
    page = q8_head_overlap.PAGE_BYTES
    bundle = image_c_sd.EXPERT_BYTES
    boot_end = MIB
    head_end = boot_end + q8_head_overlap.BAND_BYTES * q8_head_padded.BANDS
    fixed_end = head_end + ATTN
    scratch = ceil(fixed_end / page) * page
    usb_start, save_start = 0x3800000, 0x3FE0000
    usb_end = 0x3900000 if bounded_usb else 64 * MIB
    hot_before = list(range(scratch + bundle, usb_start - bundle + 1, bundle))
    hot_after = list(range(usb_end, save_start - bundle + 1, bundle)) if bounded_usb else []
    return dict(boot=[0, boot_end], head=[boot_end, head_end], attention=[head_end, fixed_end],
                cold_scratch=[scratch, scratch + bundle], usb=[usb_start, usb_end],
                save=[save_start, 64 * MIB], hot_offsets=hot_before + hot_after,
                hot_slots=len(hot_before) + len(hot_after))


def dense_head_period(receipt):
    """Project 250 bands by reusing measured incoming-fill transitions, with one fill and drain."""
    receipt = receipt.get("result", receipt)
    cases = receipt["cases"]
    order = ("larger_first", "checkpoint", "checkpoint", "larger_first")
    if (receipt.get("mode") != "image_c" or receipt.get("timing_usable") is not True
            or tuple(c["mode"] for c in cases) != order
            or any(len(c["bands"]) != 64 for c in cases)
            or receipt["board"]["bytes"] != q8_head_overlap.BAND_BYTES):
        raise ValueError("expected the verified tuned 64-band checkpoint comparison")
    projected = {mode: [] for mode in dict.fromkeys(order)}
    measured = {mode: [] for mode in projected}
    for case in cases:
        starts = [band["compute_lo"] for band in case["bands"]]
        transition = [b - a for a, b in zip(starts, starts[1:])]
        if starts[0] < 0 or case["total"] < starts[-1] or min(transition) <= 0:
            raise ValueError("expected ordered measured compute starts and final drain")
        # Residue zero is measured only as the first fill. Use in-stream unsplit fills.
        unsplit = mean(t for i, t in enumerate(transition, 1)
                       if len(q8_head_overlap.page_fragments(i, aligned=False)) == 1)
        repeat = [unsplit, *transition]
        wall = starts[0] + sum(repeat[i % 64] for i in range(1, q8_head_padded.BANDS))
        wall += case["total"] - starts[-1]
        projected[case["mode"]].append(wall)
        measured[case["mode"]].append(case["total"])
    return dict(measured_wall_count=measured, projected_wall_count=projected,
                prep_count=receipt["vector_prep"]["total"], split_residues=receipt["splits"])


def count32_elapsed(start, end):
    """Forward distance between two raw CP0 Count stamps."""
    return (end - start) & ((1 << 32) - 1)


def dense_head_through_merge(case):
    """Validate the same short wall/gap/merge sequence as the receipt decoder."""
    merge = case["global"]
    wall = count32_elapsed(case["start"], case["end"])
    gap = count32_elapsed(case["end"], merge["lo"])
    duration = count32_elapsed(merge["lo"], merge["hi"])
    total = wall + gap + duration
    if (not wall or not duration or total >= 1 << 31
            or (wall, gap, duration) != (case["total"], merge["gap"], merge["total"])):
        raise ValueError("invalid measured head or merge boundary")
    return total


def dense_head_full(receipt):
    """Read matched 32k dense-head wall, measured merge, and one vector prep."""
    receipt = receipt.get("result", receipt)
    order = ("serial", "retimed", "retimed", "serial")
    cases = receipt["cases"]
    if (receipt.get("mode") != "image_c" or receipt.get("timing_usable") is not True
            or receipt.get("rows") != 32_000 or receipt.get("timing_scope") != "band"
            or receipt["board"]["bytes"] != q8_head_overlap.BAND_BYTES
            or tuple(case["mode"] for case in cases) != order
            or any(len(case["bands"]) != q8_head_padded.BANDS or case.get("ok") != 1
                   for case in cases)):
        raise ValueError("expected the verified tuned 250-band serial/retimed comparison")
    prep = receipt["vector_prep"]["total"]
    winners = set()
    totals = {mode: [] for mode in dict.fromkeys(order)}
    for case in cases:
        merge = case["global"]
        total = dense_head_through_merge(case)
        if prep < 0:
            raise ValueError("invalid measured vector preparation")
        winners.add((merge["winner"], merge["value_bits"], merge["ties"]))
        totals[case["mode"]].append(total + prep)
    if len(winners) != 1:
        raise ValueError("expected matching global winner and tie count")
    for mode, counts in totals.items():
        if mean(counts) != receipt[mode]["with_prep_and_merge"]:
            raise ValueError("reported full-head means must match case boundaries")
    return dict(with_prep_and_merge_count=totals, prep_count=prep)


def dense_embedding_pi(token_id, head_start):
    """Read one eight-row code slab group and its contiguous scale run."""
    if not 0 <= token_id < 32_000:
        raise ValueError("expected a token from the compact tied table")
    band, row = divmod(token_id, 128)
    base = head_start + band * q8_head_overlap.BAND_BYTES
    group = row // 8
    code_plane = 128 * WIDTH
    ranges = ((base + group * 6144, 6144), (base + code_plane + group * 384, 384))
    wall = 0
    for offset, size in ranges:
        first = min(size, q8_head_overlap.PAGE_BYTES - offset % q8_head_overlap.PAGE_BYTES)
        wall += q8_head_overlap.tuned_pi_count(first)
        if first < size:
            wall += q8_head_overlap.tuned_pi_count(size - first)
    return wall


def compare_dense_image_c_history(control, receipts, capture, *, global_merge_count=None,
                                  consumer_service=None, prefetch=False):
    full = global_merge_count is None
    if full:
        head = dense_head_full(capture)
        head_totals = {mode: mean(counts) for mode, counts in head["with_prep_and_merge_count"].items()}
    else:
        if type(global_merge_count) is not int or global_merge_count < 0:
            raise ValueError("expected explicit nonnegative whole-head merge Count")
        head = dense_head_period(capture)
        head_totals = {mode: mean(walls) + head["prep_count"] + global_merge_count
                       for mode, walls in head["projected_wall_count"].items()}
    placements = {}
    for kind, bounded in (("full_usb_reservation", False), ("bounded_usb_only", True)):
        placement = dense_cart_placement(bounded_usb=bounded)
        embedding = mean(dense_embedding_pi(p.input_id, placement["head"][0])
                         for seq in control.values() for p in seq[1:])
        scenarios = {}
        for mode, head_count in head_totals.items():
            fixed_ticks = {context: fixed_body(context, "image_c", W8_MMAC_S)
                           + ceil(160 * TICK_HZ / 1e6) + embedding + head_count
                           for context in (128, 384)}
            scenarios[mode] = compare_image_c_history(
                control, receipts, slots=placement["hot_slots"], fixed_ticks=fixed_ticks,
                consumer_service=consumer_service, prefetch=prefetch)
        placements[kind] = dict(placement=placement, embedding_mean_pi_count=embedding, modes=scenarios)
    evidence = ("SIM-WITH-MEASURED-FULL-HEAD-AND-OBSERVED-EXPERT-HEAD" if full
                else "SIM-WITH-MEASURED-HEAD-PERIOD-AND-OBSERVED-EXPERT-HEAD")
    return dict(evidence=evidence,
                head=head, global_merge_count=global_merge_count, placements=placements,
                unpriced=["CPU embedding lane gather and layout integration",
                          "RDRAM placement of integrated guest and scratch",
                          "Unimplemented expert and attention service differences",
                          ("Integrated head/experts contention and repeated AB fixture transferability"
                           if full else "Shared-card feedback and 250-band timing/VI/cache drift")])


def compare_rsp_consumer_history(control, prior, head_capture, *, global_merge_count, observed=None):
    """Score prior and observed RSP consumers, preserving separate frozen HEAD sources."""
    prior = prior.get("result", prior)
    names = tuple(image_c_sd.BENCH_CASES)
    bundles = {}

    def hybrid(payload):
        cases = [case for case in payload["cases"] if case["geometry"] == "hybrid"]
        if (payload["mode"] != "image_c" or not payload["timing_usable"]
                or payload.get("file_sector") != 2448 or tuple(c["case"] for c in cases) != names):
            raise ValueError("expected the verified second-window hybrid ABBA cases")
        return {**payload, "cases": cases}

    prior = hybrid(prior)
    ends = tuple(accumulate(n * 512 for n in prior["summary"]["hybrid"]["sectors"]))

    def evaluate(label, payload, services, *, prefetch=False):
        isolated = []
        for case, before in zip(payload["cases"], prior["cases"], strict=True):
            name = case["case"]
            consume, pi = services[name]
            paired = {}
            for full in (True, False):
                replay = image_c_sd.ConsumedExpertReplay(tuple(case["observed_ticks"]), full,
                                                         ends, consume, pi, prefetch)
                paired["full_bundle" if full else "per_band"] = replay.transport_wall()
            actual = case["total_count"] if "consumer_spans" in case else None
            isolated.append(dict(case=name, schedules=paired, measured_consume_wall_count=actual,
                                 no_consumer_wall_count=before["total_count"],
                                 last_head_motion_count=case["observed_ticks"][-1] - before["observed_ticks"][-1],
                                 terminal_motion_count=None if actual is None else actual - before["total_count"]))
        bundles[label] = dict(isolated=isolated, integrated=compare_dense_image_c_history(
            control, payload, head_capture, global_merge_count=global_merge_count,
            consumer_service=services, prefetch=prefetch))

    for label, count in (("fast", 124_387), ("nominal", 127_343 + 2/3), ("slow", 130_043)):
        roles = (round(count / 2),) * 16 + (round(count / 3),) * 12
        service = dict.fromkeys(names, (roles, ()))
        evaluate("prior_serial_" + label, prior, service)
        if label == "nominal":
            evaluate("prior_prefetch_nominal", prior, service, prefetch=True)

    if observed is not None:
        observed = hybrid(observed.get("result", observed))
        if observed["summary"]["hybrid"]["sectors"] != prior["summary"]["hybrid"]["sectors"]:
            raise ValueError("expected identical descriptor geometry in .89 and .95")
        measured = {case["case"]: image_c_sd.measured_consumer(case) for case in observed["cases"]}
        evaluate("measured_serial", observed, measured)
        evaluate("measured_serial_frozen_head", prior, measured)
        evaluate("forward_prefetch_frozen_measured_head", observed, measured, prefetch=True)
        for label, extreme in (("fast", min), ("slow", max)):
            spans = [c["consumer_spans"] for c in observed["cases"]]
            by_role = {role: extreme(b["count"] for trace in spans for b in trace if b["role"] == role)
                       for role in ("gate", "up", "down")}
            costs = (by_role["gate"],) * 8 + (by_role["up"],) * 8 + (by_role["down"],) * 12
            services = {name: (costs, pi) for name, (_, pi) in measured.items()}
            evaluate("measured_serial_" + label, observed, services)
    return dict(evidence="SIM-COLD-CONSUMER-AND-FIXED-HEAD-SENSITIVITY",
                c128_fixed_body_count=fixed_body(128, "image_c", W8_MMAC_S),
                c128_all_hot_layer_count=experts((8, 8, 8), 1, "image_c", W8_MMAC_S, 0).makespan_ticks,
                scenarios=bundles)


def compare_padded_head_history(control, capture, *, global_merge_count=None, break_control=False):
    """Replace only tied-head service and embedding traffic on Q8 histories."""
    bits = (8, 8, 8)
    space = footprint(bits, 1)
    measured = q8_head_padded.resident_costs(capture, break_control=break_control)
    sequences = {name: [p.layers for p in seq[1:]] for name, seq in control.items()}
    ms_per_tick = 1000 / TICK_HZ
    arms = {}
    for arm, sample in measured["arms"].items():
        resident = sample["mean_count"]["band_total"]
        links = {}
        for link in ("tuned", "image_c"):
            head = q8_head_padded.streamed_head(
                sample.get("layout", arm), resident, measured["vector_prep"]["total"], LINKS[link][0],
                global_merge_count=global_merge_count,
            )
            head_extra = head["band_pi_bytes"] * head["bands"] - HEAD
            free_cart = 64*MIB - space["cart_bytes"]
            slots = space["slots"] + (free_cart - head_extra) // space["bundle"]
            history = {}
            for _, _, cases, _ in policies(sequences, (slots,), False):
                for policy, rows in cases.items():
                    history.setdefault(policy, []).extend(rows)
            norm = ceil(160*TICK_HZ/1e6)
            embedding = head["embedding_pi_count"]
            layers = [experts(bits, 1, link, W8_MMAC_S, misses).makespan_ticks
                      for misses in range(TOP + 1)]
            locality = {}
            for policy, rows in history.items():
                expert = mean(sum(layers[misses] for misses in row) for row in rows)
                locality[policy] = {
                    "tokens": len(rows),
                    "mean_misses": mean(map(sum, rows)),
                    "mean_token_ms": {
                        context: {
                            bound: (fixed_body(context, link, W8_MMAC_S) + expert + norm
                                    + embedding + head[bound+"_head_count"]) * ms_per_tick
                            for bound in ("serial", "ideal_overlap")
                        }
                        for context in (128, 384)
                    },
                }
            links[link] = dict(head, hot_expert_slots=slots, locality=locality)
        arms[arm] = dict(sample, links=links)
    result = dict(evidence="SIM-WITH-MEASURED-PADDED-RESIDENT-SERVICE",
                shape=[32_000, WIDTH], vector_prep=measured["vector_prep"], arms=arms,
                unpriced=[
                    "PI/RDRAM contention and overlap orchestration",
                    "CPU embedding lane gather and widened embedding representation",
                    "cross-band winner merge" if global_merge_count is None
                    else "validation of supplied cross-band winner merge Count",
                    "integration, deployment-scale service variation, and staging placement",
                ])
    if break_control:
        result["evidence"] = "SIM-WITH-MEASURED-SAME-LINKED-BREAK-SERVICE"
        result["control_minus_polling_count_per_band"] = {
            layout: {
                stage: arms[f"{layout}_intr1"]["mean_count"][stage]
                - arms[f"{layout}_intr0"]["mean_count"][stage]
                for stage in (*q8_head_padded.STAGES, "band_total")
            }
            for layout in q8_head_padded.ARMS
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r"))
    parser.add_argument("probes", nargs="*", type=argparse.FileType("r"))
    parser.add_argument("--deep", action="store_true", help="search DP and staging depths")
    parser.add_argument("--image-c-observations", type=argparse.FileType("r"), metavar="JSON",
                        help="replay legacy HEAD receipts or verified extent comparison on Q8 history")
    physical_head = parser.add_mutually_exclusive_group()
    physical_head.add_argument("--q8-padded-head", type=argparse.FileType("r"), metavar="JSON",
                               help="replay the v6 tied head with a verified padded capture result")
    physical_head.add_argument("--q8-break-head", type=argparse.FileType("r"), metavar="JSON",
                               help="compare verified same-linked BREAK control and polling-only")
    physical_head.add_argument("--q8-dense-head-period", type=argparse.FileType("r"), metavar="JSON",
                               help="combine verified dense head period with --image-c-observations")
    physical_head.add_argument("--q8-dense-head-full", type=argparse.FileType("r"), metavar="JSON",
                               help="use a verified full 250-band head with measured prep and merge")
    rsp_consumer = parser.add_mutually_exclusive_group()
    rsp_consumer.add_argument("--image-c-rsp-prior", action="store_true",
                              help="run .95 consumer shape and bounded prefetch forecasts on .89 HEAD")
    rsp_consumer.add_argument("--image-c-rsp-observations", type=argparse.FileType("r"), metavar="JSON",
                              help="also compare measured .95 consumer and HEAD spans")
    parser.add_argument("--q8-global-merge-count", type=int, metavar="COUNT",
                        help="optional whole-head merge service for either physical head replay")
    parser.add_argument("--q8-head-band", nargs=2, type=int, metavar=("LOW", "HIGH"),
                        help="report the optional resident pre-interleaved band using "
                             "the supplied RSP cycles per invocation")
    parser.add_argument("--q8-head-cpu-issue-floor", action="store_true",
                        help="include the linked nonzero fixture CPU issue floors")
    args = parser.parse_args()
    if args.q8_head_cpu_issue_floor and args.q8_head_band is None:
        parser.error("--q8-head-cpu-issue-floor requires --q8-head-band")
    dense_head = args.q8_dense_head_period or args.q8_dense_head_full
    head_capture = args.q8_padded_head or args.q8_break_head or dense_head
    if args.q8_global_merge_count is not None and head_capture is None:
        parser.error("--q8-global-merge-count requires a physical head replay")
    if (args.image_c_rsp_prior or args.image_c_rsp_observations) and dense_head is None:
        parser.error("cold RSP replay requires a dense head and .89 extent receipt")
    control = read_trace(args.trace)[0][8, "free"]
    if dense_head is not None:
        if not args.image_c_observations or args.deep or args.probes or args.q8_head_band is not None:
            parser.error("dense head replay requires an extent receipt and standalone timing options")
        if (args.q8_dense_head_full is None) != (args.q8_global_merge_count is not None):
            parser.error("supply explicit merge Count for the period replay only")
        extent = json.load(args.image_c_observations)
        period = json.load(dense_head)
        options = {"global_merge_count": args.q8_global_merge_count}
        if args.image_c_rsp_prior or args.image_c_rsp_observations:
            observed = json.load(args.image_c_rsp_observations) if args.image_c_rsp_observations else None
            replay = compare_rsp_consumer_history(control, extent, period, observed=observed, **options)
        else:
            replay = compare_dense_image_c_history(control, extent, period, **options)
        print(json.dumps(replay, indent=2))
        return
    if head_capture is not None:
        if args.deep or args.probes or args.q8_head_band is not None or args.image_c_observations:
            parser.error("padded head replay is a standalone Q8 scenario with one expert staging slot")
        payload = json.load(head_capture)
        print(json.dumps(compare_padded_head_history(
            control, payload.get("result", payload), global_merge_count=args.q8_global_merge_count,
            break_control=args.q8_break_head is not None,
        ), indent=2))
        return
    if args.image_c_observations is not None:
        if args.deep or args.probes or args.q8_head_band is not None:
            parser.error("image C HEAD replay supports Q8 with one cart staging slot")
        print(json.dumps(compare_image_c_history(control, json.load(args.image_c_observations)),
                         indent=2))
        return
    data = dict(evidence="SIM-UNVALIDATED", deep=args.deep,
                direct={str(c): direct_stats(control, c) for c in (128, 384)},
                q8=solve(control, (8, 8, 8), args.deep), probes={})
    if args.q8_head_band is not None:
        cycles = tuple(args.q8_head_band)
        cpu = q8_head_band.linked_cpu_issue_floors() if args.q8_head_cpu_issue_floor else None
        band = q8_head_band.predict(cycles, cpu)
        if cpu is not None:
            band["cpu_scenario"] = "linked_nonzero_fixture_issue_floors"
        data["q8_preinterleaved_head_band"] = band
    for stream in args.probes:
        arms, meta = read_trace(stream)
        b = int(meta["BYTES"][0])
        bits = (b, b, int(meta.get("DOWN", [b])[0]))
        label = "q" + "".join(map(str, bits)) + ("_weighted" if "CALIBRATION" in meta else "")
        if label in data["probes"]:
            parser.error("duplicate probe " + label)
        if footprint(bits, 1)["bundle"]*288 != int(meta["BYTES"][1]):
            parser.error("expert byte count mismatch")
        quality = compare(control, arms, b)
        data["probes"][label] = dict(meta=meta, quality=quality,
            staged=solve(arms[b, "free"], bits, args.deep))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
