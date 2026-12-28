"""Warm token scheduling for public models, with optional streamed ONNX lowering.

For installations without ONNX on the scheduling host, pipe --prepare into
--prepared. The serialized inputs contain shapes, prices and no weights.

Use --early-sd --models smol --contexts 128 --heads 8 to compare staging
counts and sizes at fixed compute and PI order. --cart-kib is the total
usable cart budget including the program. The early mode samples the feasible
slot range for each placement and reports its limits. Use --slots to name
counts explicitly. A placement is a capacity estimate, not a ROM map.
--sd-release full keeps the same job layout and waits for every job in its
slot. --sd-no-overlap keeps the same service prices with exclusive SD/PI.
"""
import argparse
from dataclasses import asdict, replace
import json
from math import ceil, isfinite, isqrt
from pathlib import Path
import sys

from .cart_regions import SPLIT, USB, placement as cart_placement
from .cart_schedule import (CART, RAM, RESOURCES, SD_MODES, EarlySD, InsufficientCartCapacity, StagedRead,
                            _clusters, early_issue, issue, place_state, refills, staging_metrics)
from .projection_tick import TICK_HZ, Stage, lower
from .resource_dag import Task, chrome_trace, schedule_tasks

MODELS = ("boris", "smol", "klm", "haidass")
MS = 1000 / TICK_HZ


def describe(model, context, head_bits, state_bits=32):
    if model == "klm":
        from .klm_tick import describe as recurrent
        return recurrent(context, head_bits, state_bits=state_bits)
    from .public_graph import describe as dense
    return dense(model, context, head_bits)


def inputs(models, contexts, heads):
    for model in models:
        for context in contexts:
            for head in heads:
                for state in ((32, 16) if model == "klm" else (32,)):
                    g, stages, memory = describe(model, context, head, state)
                    yield model, g, stages, memory


def serialize(rows):
    import networkx as nx

    for name, g, stages, memory in rows:
        yield json.dumps((name, nx.node_link_data(g, edges="edges"), stages, memory), default=asdict)


def deserialize(lines):
    import networkx as nx

    for line in lines:
        name, data, stages, memory = json.loads(line)
        yield (name, nx.node_link_graph(data, edges="edges"),
               {n: [Stage(**s) for s in seq] for n, seq in stages.items()}, memory)


def slot_plan(uploads, *, fixed, lookup, stream_head, bank, cart_limit, job_bytes, requested):
    """Bound live cart slots before scheduling. Every slot may need a full descriptor list."""
    if isinstance(requested, int):
        requested = (requested,)
    if not bank:
        return dict(mode="resident", counts=[0], limits={}, requested=requested, rejected={}, exhaustive=True)
    if not 512 <= job_bytes <= 128 << 10 or job_bytes % 512:
        raise ValueError("invalid SD descriptor size")
    # Only cold-capable slabs can pay for extra staging by leaving the cart.
    locked = 0 if stream_head else sum(t["size"] for t in uploads.values() if t["weight"] == "vocab")
    room = cart_limit - fixed - lookup - locked
    low = min(cart_limit, USB) - fixed - lookup
    groups = sum(1 for _ in _clusters(uploads, bank, stream_head))
    limits = dict(cart=max(0, room // bank), below_usb=max(0, low // bank),
                  descriptors=63 // ceil(bank / job_bytes), groups=groups)
    upper = min(limits.values())
    if requested is None:
        # Keep historical controls, one interior point and the constrained
        # endpoint. Bound work independently of cart size and checkpoint.
        trials = range(1, upper + 1) if upper <= 5 else (1, 2, 3, isqrt(3 * upper), upper)
    else:
        trials = requested
    counts = sorted({n for n in trials if 1 <= n <= upper})
    rejected = {n: [key for key, limit in limits.items() if n > limit]
                for n in requested or () if n > upper}
    return dict(mode="sampled" if requested is None else "explicit", counts=counts,
                limits=limits, requested=requested, rejected=rejected, exhaustive=len(counts) == upper)


def plans(g, stages, memory, rings=(256, 512, 1024), banks=(128, 256, 512), *,
          slots=2, cart_limit=CART, skip_infeasible=False, early=None):
    """Enumerate buffer placements in KiB. Prices include full token readout."""
    w8 = ["vocab"] if g.graph["head_bits"] == 8 else []
    for kib in rings:
        ring = kib << 10
        if memory.get("matrix_state_bits") == 16 and memory["rdram_bytes"] + ring > RAM:
            continue  # evaluate FP16 retention only as an all-local alternative
        calls, layout = place_state(g, stages, memory, ring)
        uploads = {}
        tasks, info = lower(g, w8_weights=w8, extended_w8=True, declaration_order=True,
                            stages=calls, transfers=uploads, staging_bytes=ring)
        if info["unpriced_operator_cuts"]:
            raise ValueError(f"missing service costs: {info['unpriced_operator_cuts']}")
        last, _ = g.graph["outputs"]["logits"]
        tasks.append(Task("sample", ceil(800 / 1e6 * TICK_HZ), ("cpu",), (last + ".projected",)))
        fixed = memory["cart_fixed_bytes"] + layout["spill_cart_bytes"]
        image = fixed + info["unique_projection_bytes"]
        traffic = info["traffic"]
        weights = traffic["w4_bytes"] + traffic.get("w8_bytes", 0)
        if weights != info["unique_projection_bytes"]:
            raise ValueError("cold placement expects one visit per weight")
        pi = (weights + memory["lookup_pi_bytes"] + layout["spill_pi_read_bytes"]
              + layout["spill_pi_write_bytes"])
        # A cold token lookup cannot wait for the output scan. Allow a
        # separate random SD fetch into its own cart slot. Reserve a complete
        # band, including both 576-column partials if present. Charge a miss
        # on every lookup, even when the requested token might be hot.
        for stream in (False, True) if image > cart_limit else (False,):
            lookup = bursts = 0
            if stream:
                if w8:
                    split = g.nodes["value:vocab"]["shape"][1] > 512
                    lookup, bursts = 66048 + (8192 if split else 0), 1 + int(split)
                else:
                    slab = max(x["size"] for x in uploads.values() if x["weight"] == "vocab")
                    lookup, bursts = ceil(slab / 512) * 512, 1
                # A slab need not start at a sector boundary.
                lookup += 512 * bursts
            for kib_bank in banks if image > cart_limit else (0,):
                bank = kib_bank << 10
                menu = None if early is None else slot_plan(
                    uploads, fixed=fixed, lookup=lookup, stream_head=stream, bank=bank,
                    cart_limit=cart_limit, job_bytes=early.job_bytes, requested=slots)
                for count in menu["counts"] if menu else (slots,):
                    transfers = {k: v.copy() for k, v in uploads.items()}
                    try:
                        placement = refills(transfers, image + lookup, bank, stream_head=stream,
                                            slots=count, cart_limit=cart_limit)
                    except InsufficientCartCapacity:
                        if not skip_infeasible:
                            raise
                        continue
                    storage = placement[2]
                    sd = storage["sd_weight_bytes"] + (512 if memory.get("sd_row_store_bytes") else 0)
                    row = dict(**layout, **storage, pi_bytes=pi, sd_bytes=sd + lookup, image_bytes=image,
                               streamed_head=stream, gather_sd_bytes=lookup, gather_bursts=bursts,
                               projections=traffic["projection_calls"], projection_bytes=weights)
                    if menu:
                        row["slot_plan"] = dict(menu, slots=count)
                    yield row, (tasks, placement, transfers, info)


def _embedding_program(g, tasks, layout, rate):
    if layout["streamed_head"]:
        node, = [n for n in g if g.nodes[n]["op"] == "Gather"]
        before = next(t for t in tasks if t.name == node + ".read")
        cost = layout["gather_bursts"] * 793 + layout["gather_sd_bytes"] / rate
        read = Task("embedding.sd", ceil(cost * TICK_HZ / 1e6), ("sd",), before.depends_on)
        i = tasks.index(before)
        fetch = Task(before.name, before.ticks, before.resources, (read.name,))
        tasks = tasks[:i] + [read, fetch] + tasks[i + 1:]
    return tasks


def issue_program(g, tasks, layout, placement, mode):
    yield from issue(_embedding_program(g, tasks, layout, SD_MODES[mode]), placement, mode)


def compare_early(model, g, stages, memory, *, rings, banks, cart_limits, policy, slot_counts=None):
    """Reuse one lowered graph per cart/ring across the slot comparisons."""
    for cart_limit in cart_limits:
        for layout, (base, placement, transfers, _) in plans(
                g, stages, memory, rings=rings, banks=banks, slots=slot_counts,
                cart_limit=cart_limit, early=policy):
            slots = layout["slot_plan"]["slots"]
            # Keep aggregate timing controls even if the whole slabs do not
            # pack around the USB hole. Label those rows as unplaced.
            fit = cart_placement(layout, transfers, limit=cart_limit, slots=slots)
            layout["slot_plan"].update(fit)
            first, cold, _ = placement
            readers = {}
            for name, refill in cold.items():
                tr = transfers[name]
                readers.setdefault(refill, []).append((name, tr["sd_bank_offset"] + tr["size"]))
            base = _embedding_program(g, base, layout, policy.rate)
            after = ("embedding.sd",) if layout["streamed_head"] else ()
            batches = [StagedRead(name, size, tuple(readers[name]), after)
                       for name, size, _ in first.values()]
            slot_bytes = layout["sd_bank_bytes"]
            if batches:
                tasks, leases, ready = early_issue(
                    base, batches, replace(policy, slots=slots, slot_bytes=slot_bytes))
            else:
                tasks, leases, ready = base, [], {}
            plan = schedule_tasks(tasks, RESOURCES)
            metrics = staging_metrics(base, plan, leases, ready)
            yield dict(model=model, revision=g.graph["revision"], context=g.graph["context"],
                       head_bits=g.graph["head_bits"], evidence=plan.evidence,
                       state_bits=memory.get("matrix_state_bits"), scheduler="bounded_early_sd",
                       cart_limit_bytes=cart_limit, slots=slots if batches else 0,
                       reserved_staging_bytes=slots * slot_bytes, policy=asdict(policy) | {
                           "slots": slots if batches else 0, "slot_bytes": slot_bytes},
                       ms=plan.makespan_ticks * MS, **metrics,
                       pi_release_wait_ms=metrics["pi_release_wait_ticks"] * MS, **layout)


def _trace(model, g, result, transfers):
    trace = chrome_trace(result, TICK_HZ, f"{model} warm decode, context {g.graph['context']}")
    for event in trace["traceEvents"]:
        if event["ph"] == "X":
            key = event["name"]
            event["args"].update(task_id=key, **transfers.get(key, {}))
            node = key.split(".")[0]
            if node in g:
                event["name"] = key.replace(node, g.nodes[node]["name"], 1)
    return trace


def compare(model, g, stages, memory, *, modes=tuple(SD_MODES), traces=False, **sizes):
    best, options = {}, {m: [] for m in modes}
    for layout, (base, placement, transfers, info) in plans(g, stages, memory, **sizes):
        for mode in modes:
            tasks = list(issue_program(g, base, layout, placement, mode))
            plan = schedule_tasks(tasks, RESOURCES)
            service = {k: v * MS for k, v in plan.resource_busy_ticks.items()}
            floor = max(plan.dependency_lower_bound_ticks * MS, *service.values())
            ms = plan.makespan_ticks * MS
            options[mode].append(dict(ms=ms, lower_bound_ms=floor, **layout))
            if mode not in best or ms < best[mode][0]["ms"]:
                selected = dict(model=model, revision=g.graph["revision"], evidence=plan.evidence,
                                context=g.graph["context"], head_bits=g.graph["head_bits"], mode=mode,
                                state_bits=memory.get("matrix_state_bits"), memory=memory,
                                cuts=info["operator_cuts"], unpriced=info["unpriced_operator_cuts"],
                                tasks=len(tasks), resource_ms=service, **options[mode][-1])
                best[mode] = selected, plan, transfers
    for mode in modes:
        row, plan, transfers = best[mode]
        row["placements"] = options[mode]
        if traces and (row["context"], row["head_bits"], mode) == (384, 8, "concurrent") and row["state_bits"] != 16:
            row["trace"] = _trace(model, g, plan, transfers)
        yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--contexts", type=int, nargs="+")
    parser.add_argument("--heads", type=int, choices=(4, 8), nargs="+")
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--trace-dir", type=Path)
    trace.add_argument("--include-traces", action="store_true", help="embed 384-position W8 concurrent traces")
    stream = parser.add_mutually_exclusive_group()
    stream.add_argument("--prepare", action="store_true", help="emit priced graph JSON lines")
    stream.add_argument("--prepared", action="store_true", help="read priced graphs on stdin")
    stream.add_argument("--extract", action="store_true", help="extract traces from a streamed run")
    parser.add_argument("--early-sd", action="store_true", help="compare independent SD and PI staging")
    early = parser.add_argument_group("Placement and service options (require --early-sd)")
    early.add_argument("--slots", nargs="+", type=int, help="exact slot counts instead of resource-derived samples")
    early.add_argument("--slot-kib", nargs="+", type=int)
    early.add_argument("--cart-kib", nargs="+", type=int)
    early.add_argument("--ring-kib", nargs="+", type=int)
    early.add_argument("--sd-job-kib", type=int)
    early.add_argument("--sd-release", choices=("prefix", "full"))
    early.add_argument("--sd-mb-s", type=float)
    early.add_argument("--sd-command-us", type=float)
    early.add_argument("--sd-publish-us", type=float)
    early.add_argument("--sd-observe-us", type=float)
    early.add_argument("--sd-visibility-us", type=float)
    early.add_argument("--sd-no-overlap", action="store_true", default=None,
                       help="serialize SD and PI at the same service rates")
    args = parser.parse_args(argv)
    defaults = dict(slots=None, slot_kib=(128, 256, 512), cart_kib=(USB >> 10, SPLIT >> 10),
                    ring_kib=(1024,), sd_job_kib=128, sd_release="prefix",
                    sd_mb_s=SD_MODES["concurrent"], sd_command_us=204, sd_publish_us=0,
                    sd_observe_us=0, sd_visibility_us=0, sd_no_overlap=False)
    supplied = {name for name in defaults if getattr(args, name) is not None}
    if supplied and not args.early_sd:
        flags = ", ".join("--" + k.replace("_", "-") for k in sorted(supplied))
        parser.error(f"choose --early-sd to apply {flags}")
    if args.early_sd and (args.prepare or args.extract or args.include_traces or args.trace_dir):
        parser.error("--early-sd emits placement rows only, use live graphs or --prepared")
    if (args.prepared or args.extract) and (args.models or args.contexts or args.heads):
        parser.error("streamed inputs already select graphs, pass --models/--contexts/--heads to --prepare")
    if args.prepare and (args.include_traces or args.trace_dir):
        parser.error("--prepare emits graphs only, request traces at scheduling time")
    if args.extract and args.include_traces:
        parser.error("pass --include-traces at scheduling time, before --extract")
    if args.extract and not args.trace_dir:
        parser.error("--extract requires --trace-dir to write the embedded traces")
    rows = inputs(args.models or MODELS, args.contexts or (128, 384, 512), args.heads or (8, 4))
    if args.prepare:
        for line in serialize(rows):
            print(line)
        return
    if args.prepared:
        rows = deserialize(sys.stdin)
    if args.early_sd:
        for key, default in defaults.items():
            if key not in supplied:
                setattr(args, key, default)
        for key, limit in (("slots", 63), ("slot_kib", USB >> 10),
                           ("cart_kib", SPLIT >> 10), ("ring_kib", RAM >> 10)):
            if any(not 1 <= value <= limit for value in getattr(args, key) or ()):
                parser.error(f"--{key.replace('_', '-')} must be in 1..{limit}")
        if not 1 <= args.sd_job_kib <= 128:
            parser.error("--sd-job-kib must be in 1..128")
        if not isfinite(args.sd_mb_s) or args.sd_mb_s <= 0:
            parser.error("--sd-mb-s must be positive and finite")
        for key in ("sd_command_us", "sd_publish_us", "sd_observe_us", "sd_visibility_us"):
            value = getattr(args, key)
            if not isfinite(value) or value < 0:
                parser.error(f"--{key.replace('_', '-')} must be nonnegative and finite")
        policy = EarlySD(1, 512, job_bytes=args.sd_job_kib << 10, prefix=args.sd_release == "prefix",
                         rate=args.sd_mb_s, command_us=args.sd_command_us, publish_us=args.sd_publish_us,
                         observe_us=args.sd_observe_us, visibility_us=args.sd_visibility_us,
                         overlap=not args.sd_no_overlap)
        try:
            results = [row for data in rows for row in compare_early(
                *data, rings=args.ring_kib, banks=args.slot_kib, slot_counts=args.slots,
                cart_limits=[kib << 10 for kib in args.cart_kib], policy=policy)]
        except ValueError as exc:
            parser.error(str(exc))
        if not results:
            parser.error("no feasible placement within cart, RDRAM and 63-descriptor limits")
        if supplied - {"cart_kib", "ring_kib"} and not any(row["slots"] for row in results):
            parser.error("staging options do not apply to the selected resident placements")
    else:
        results = (json.load(sys.stdin) if args.extract else
                   [row for data in rows for row in compare(*data, traces=args.include_traces or args.trace_dir)])
    if not results:
        parser.error("empty simulation")
    if (args.trace_dir or args.include_traces) and not any("trace" in row for row in results):
        parser.error("no trace to export, select context 384 with an 8-bit head and include traces")
    if args.trace_dir:
        for row in results:
            if "trace" in row:
                target = args.trace_dir / (row["model"] + "-384.trace.json")
                target.write_text(json.dumps(row.pop("trace")) + "\n")
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
