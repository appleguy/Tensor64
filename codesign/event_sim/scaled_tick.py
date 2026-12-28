"""Warm S1/S2 decode schedules. Estimates, not console measurements."""
import argparse
from dataclasses import replace
import json
from math import ceil
from pathlib import Path

import networkx as nx

from .gdn2_tick import cost
from .projection_tick import (CAPACITIES, PI_MB_S, PI_SETUP_US, TICK_HZ,
                              W4_MMAC_S, W8_MMAC_S, Stage, lower)
from .resource_dag import ScheduleError, Task, chrome_trace, schedule_tasks
from .scaled_graph import DOMAIN, HEADS, HEAD_DIM, WIDTH, footprint, graph

MIB = 1 << 20
BASE_STAGING = 256 << 10  # already in footprint.other_rdram_budget_bytes
TARGET_MS = 1200
MS = 1000 / TICK_HZ
# Pyra 50M vector proxies (512 hidden, 8 x 64). Split the 215 us norm and
# causal-filter budget and the 180 us RoPE/value/KV budget across actual calls.
CPU_US = {
    "RMSNorm": 125, "CausalProjection": 30, "QKNormRoPE": 60,
    "KVAppend": 60, "ReusedValue": 30, "HeadGate": 975,
    "SigmoidGate": 315,  # klm_tick: post-projection CPU gate proxy, bias folded in
    "CausalLexicalFilter": 215, "LexicalGatedResidual": 215,
    "MoERouter": 975 + 80, "RoutedCombine": 3 * 80,
}
# History writes are folded into their producers. Charge the whole post-GEMV
# mixer at its final join, once both the gate and the recurrent input are ready.
FOLDED = {"CanonAppend", "LexicalAppend", "ShortConvAppend",
          "ShortCausalConvSiLU", "GDN2RecurrentStep", "RoutedIdentity"}


def routing_fences(g):
    """Follow rank provenance to *all* private projections, including down."""
    origin, fences = {}, {}
    for node in nx.topological_sort(g):
        op = g.nodes[node]["op"]
        if op == "RoutedIdentity":
            parents = [p for p in g.predecessors(node) if g.nodes[p]["op"] == "MoERouter"]
            if len(parents) != 1:
                raise ValueError("unbound expert address")
            origin[node] = node
        elif op != "RoutedCombine":
            sources = {origin[p] for p in g.predecessors(node) if p in origin}
            if sources:
                if len(sources) != 1:
                    raise ValueError("rank streams joined before combine")
                origin[node] = sources.pop()
                if op == "Gemm":
                    fences[node] = origin[node]
    return fences


def attention_stages(span, heads, head_dim):
    work = span * heads * head_dim
    return [Stage("qk", "rsp", work / 14.804),
            Stage("softmax", "cpu", 24 + span * heads / 4),
            Stage("av", "rsp", work / 18.102)]


def _stages(g, memory, pinned, mixer_ms):
    calls = {}
    # Rows reside contiguously in the cart. With 2-byte scales the worst
    # start offset is 6 bytes on an 8-byte boundary, including the tail.
    row_bytes = memory["lexical_selected_payload_max_bytes_per_token"]
    embedding_bytes = 0 if pinned else memory["embedding_w8_group_bytes_per_token"]
    lookup_bytes = 0
    for node, data in g.nodes(data=True):
        op = data["op"]
        if op in ("Input", "Initializer", "Gemm"):
            continue
        a = data["attrs"]
        if not data["domain"] and op == "Gather":
            read = [] if pinned else [Stage("embedding_read", "pi", 2 * PI_SETUP_US + embedding_bytes / PI_MB_S)]
            calls[node] = [*read, Stage("decode", "cpu", 90)]
        elif not data["domain"] and op == "Add":
            calls[node] = [Stage("residual", "cpu", 80)]
        elif data["domain"] != DOMAIN:
            continue
        elif op == "HashedLexicalRows":
            banks = a["banks"]
            lookup_bytes = banks * 8 * ceil((row_bytes / banks + 6) / 8)
            calls[node] = [Stage("hash", "cpu", 80),
                           Stage("rows", "pi", banks * PI_SETUP_US + lookup_bytes / PI_MB_S)]
        elif op == "GroupedCausalAttention":
            calls[node] = attention_stages(a["span"], a["heads"], a["head_dim"])
        elif op == "SwiGLU":
            width = next(e["shape"][-1] for _, _, e in g.in_edges(node, data=True)
                         if e["slot"] == 0)
            calls[node] = [Stage("swiglu", "cpu", 30 + width / 8)]
        elif op == "GatedOutputRMSNorm":
            calls[node] = [Stage("mixer", "cpu", mixer_ms * 1000)]
        elif op in FOLDED:
            if op == "GDN2RecurrentStep" and (a["heads"], a["head_dim"]) != (HEADS, HEAD_DIM):
                raise ValueError("mixer geometry has no price")
            calls[node] = []
        elif op in CPU_US:
            calls[node] = [Stage(op, "cpu", CPU_US[op])]
    return calls, lookup_bytes + embedding_bytes


def program(g, memory, *, staging_bytes=BASE_STAGING, pinned=False, mixer_ms=None, transfers=None):
    if mixer_ms is None:
        mixer_ms = cost()["cpu_fp32_one_complete_mixer_ms"][-1]
    calls, lookups = _stages(g, memory, pinned, mixer_ms)
    fences = routing_fences(g)
    tasks, info = lower(g, w8_weights=["vocab"], declaration_order=True, stages=calls,
                        fetch_after=fences, staging_bytes=staging_bytes,
                        resident_weights=["vocab"] if pinned else (), transfers=transfers)
    if info["unpriced_operator_cuts"]:
        raise ValueError(f"unpriced calls: {info['unpriced_operator_cuts']}")
    if info["unique_projection_bytes"] != memory["projection_bytes"]:
        raise ValueError("projection inventory mismatch")
    last, _ = g.graph["outputs"]["logits"]
    tasks.append(Task("sample", ceil(800 * TICK_HZ / 1e6), ("cpu",), (f"{last}.projected",)))
    n = info["traffic"]
    info.update(
        staging_bytes=staging_bytes or BASE_STAGING, layout="ring" if staging_bytes else "two banks",
        pinned_vocab=pinned, gated_projections=len(fences),
        rdram_bytes=memory["rdram_total_bytes"] + info["resident_projection_bytes"]
                    + (staging_bytes or BASE_STAGING) - BASE_STAGING,
        lookup_pi_bytes=lookups, pi_bytes=n["w4_bytes"] + n.get("w8_bytes", 0) + lookups)
    return tasks, info


def _overlap(schedule, left, right):
    def intervals(resource):
        return sorted((s.start, s.end) for s in schedule.spans if resource in s.resources)
    a, b = intervals(left), intervals(right)
    i = j = ticks = 0
    while i < len(a) and j < len(b):
        ticks += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return ticks * MS


def _metrics(schedule):
    service = {k: v * MS for k, v in schedule.resource_busy_ticks.items()}
    floor = max(schedule.dependency_lower_bound_ticks * MS, *service.values())
    return dict(ms=schedule.makespan_ticks * MS, service_ms=service,
                pi_rsp_overlap_ms=_overlap(schedule, "pi", "rsp"), lower_bound_ms=floor)


def compare(architecture, context, *, solver_seconds=0, trace=None, dense=None):
    """Search feasible staging allocations. Reuse the same graph and prices."""
    g = graph(architecture, context, dense=dense)
    memory = footprint(architecture, context, dense=dense)
    head_bytes = g.nodes["value:vocab"]["shape"][0] * (WIDTH + 4)
    if memory["cart_image_budget_bytes"] > 64 * MIB:
        raise ValueError("cart overflow: requires an explicit SD placement and service model")
    options = []
    best = None
    for pinned in (False, True):
        for kib in (0, 256, 512, 1024, 2048, 3072):
            staging = kib << 10 or None
            extra = (staging or BASE_STAGING) - BASE_STAGING + (head_bytes if pinned else 0)
            if memory["rdram_total_bytes"] + extra > 8 * MIB:
                continue
            transfers = {} if trace is not None else None
            tasks, info = program(g, memory, staging_bytes=staging, pinned=pinned, transfers=transfers)
            plan = schedule_tasks(tasks, CAPACITIES)
            row = {k: info[k] for k in ("layout", "staging_bytes", "pinned_vocab", "rdram_bytes", "pi_bytes")}
            row.update(_metrics(plan))
            options.append(row)
            key = (plan.makespan_ticks, info["rdram_bytes"])
            if best is None or key < best[0]:
                best = (key, tasks, plan, info, staging, pinned, transfers)
    if best is None:
        raise ValueError("no layout fits RDRAM")
    _, tasks, plan, info, staging, pinned, transfers = best
    # A solver replay pins release times. Only the unpinned DAG provides
    # a valid critical-path lower bound for alternative issue orders.
    greedy = plan
    solver = {}
    if solver_seconds:
        from .cpsat_pipeline import solve_pipeline
        try:
            solution = solve_pipeline(tasks, CAPACITIES, time_limit_s=solver_seconds, warm_start=True)
        except ScheduleError as exc:
            if str(exc) != "CP-SAT: UNKNOWN":
                raise
            solver = dict(status="UNKNOWN", optimal=False, selected=False)
        else:
            solver = dict(ms=solution.makespan_ticks * MS, bound_ms=solution.bound_ticks * MS,
                          optimal=solution.optimal, selected=solution.makespan_ticks < plan.makespan_ticks)
            if solver["selected"]:
                plan = solution.replay
    # A fixed issue order for DMA is a constraint, not proof of global optimality.
    if trace is not None:
        event_trace = chrome_trace(plan, TICK_HZ, f"{architecture} warm token, context {context}")
        for event in event_trace["traceEvents"]:
            if event["ph"] == "X":
                name = event["name"]
                event["args"]["task_id"] = name
                if name in transfers:
                    event["args"].update(transfers[name])
                node = event["name"].split(".")[0]
                if node in g:
                    event["name"] = event["name"].replace(node, g.nodes[node]["name"], 1)
        Path(trace).write_text(json.dumps(event_trace) + "\n")
    fast, slow = cost()["cpu_fp32_one_complete_mixer_ms"]
    fast_plan = greedy
    if memory["gdn_fp32_matrix_bytes"]:
        fast_tasks, _ = program(g, memory, staging_bytes=staging, pinned=pinned, mixer_ms=fast)
        fast_plan = schedule_tasks(fast_tasks, CAPACITIES)
    def reduced_rate(*resources):
        # Preserve the chosen issue times as earliest starts. Longer service can
        # force more slips downstream, including through slab-release fences.
        delayed = [replace(t, ready_tick=s.start,
                           ticks=ceil(t.ticks * 1.25) if set(resources).intersection(t.resources) else t.ticks)
                   for t, s in zip(tasks, plan.spans, strict=True)]
        return schedule_tasks(delayed, CAPACITIES).makespan_ticks * MS

    selected = {**info, **_metrics(plan)}
    selected["lower_bound_ms"] = max(_metrics(greedy)["lower_bound_ms"], solver.get("bound_ms", 0))
    return dict(evidence=plan.evidence, architecture=architecture, context=context, memory=memory,
                scope="Warm token, cart only. No prefill, shared-bus contention model or display stalls.",
                rates=dict(pi_mb_s=PI_MB_S, pi_setup_us=PI_SETUP_US, w4_mmac_s=W4_MMAC_S,
                           w8_mmac_s=W8_MMAC_S, qk_mmac_s=14.804, av_mmac_s=18.102),
                placements=options, solver=solver, selected=selected,
                margin_ms=TARGET_MS - plan.makespan_ticks * MS,
                sensitivity=dict(mixer_ms=[fast, slow], low_mixer_list_ms=fast_plan.makespan_ticks * MS,
                                 rsp_80pct_rate_ms=reduced_rate("rsp"),
                                 pi_80pct_rate_ms=reduced_rate("pi"),
                                 pi_rsp_80pct_rate_ms=reduced_rate("pi", "rsp")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["S1", "S2", "both"], default="both")
    parser.add_argument("--contexts", type=int, nargs="+", default=[128, 384])
    parser.add_argument("--solver-seconds", type=float, default=0, help="CP-SAT per selected layout")
    parser.add_argument("--trace-dir", type=Path, help="Existing folder for Perfetto traces")
    args = parser.parse_args()
    results = []
    for model in (("S1", "S2") if args.model == "both" else (args.model,)):
        for context in args.contexts:
            trace = args.trace_dir / f"{model}-{context}.trace.json" if args.trace_dir else None
            results.append(compare(model, context, solver_seconds=args.solver_seconds, trace=trace))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
