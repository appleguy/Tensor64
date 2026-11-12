#!/usr/bin/env python3
"""SIM: specialized G3 pages versus the SAME-unroll, single-image generic.

No console/emulator operation. JSON on stdout is deterministic for its inputs.
Counts come from captured command order plus source-derived branch elision;
exposed cycles, CPU preparation overlap and extra dispatch cost are assumptions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from codesign.tick_e2e.imem_paging import DPC_PER_TICK, ImemPageModel, TICK_HZ

CAPTURE = ROOT / "codesign/tick_e2e/g3_tick_bound_real_capture.json"
V4 = ROOT / "codesign/tick_e2e/imem_dma_probe_console_20261111.json"
RSP_HZ = 62_500_000  # VENDOR/DOC nominal RCP domain, not CPU Count.
UNITS = ("command", "32row_chunk", "K64_group")
MODES = ("cached", "wide")


def integer(value, name, minimum=0):
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f"{name}: expected an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: expected an integer") from exc
    if str(result) != str(value) or result < minimum:
        raise ValueError(f"{name}: invalid integer {value!r}")
    return result


def nonnegative(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(path):
    path = Path(path).resolve()
    return {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "sha256": digest(path)}


def command_order(record):
    """Reconstruct sync omissions only where first-use shape allocation permits.

    edge_capture.h:g3_edge_group_shape assigns consecutive indices on first use.
    Event 120 covers queued commands but not path=1 synchronous commands.
    This capture has one Engram call between first-use shapes 9 and 11; the
    rank factors follow the decoder loop. Missing/repeated/unknown work fails.
    """
    data = record["instrumented"]
    if data["ticks_per_second"] != TICK_HZ or not data["exactness"]["passed"]:
        raise ValueError("capture clock or exactness mismatch")
    if integer(data["group_meta"]["lost"], "lost") or any(
            integer(data["meta"][k], k) for k in ("lost_main", "lost_irq")):
        raise ValueError("capture lost records")
    shapes = {}
    for row in data["matrix_counts"]:
        r = {k: integer(row[k], k) for k in
             ("shape", "rows", "cols", "commands", "groups", "path", "matrix", "layer")}
        if r["shape"] in shapes or not r["commands"] or not r["rows"] or not r["cols"]:
            raise ValueError("duplicate shape or empty geometry")
        if r["rows"] % 32 or r["cols"] % 64:
            raise ValueError("shape is outside the whole four-tile-group ABI")
        if r["groups"] != r["commands"] * (r["rows"] // 32) * (r["cols"] // 64):
            raise ValueError("captured groups disagree with command geometry")
        shapes[r["shape"]] = r
    if sorted(shapes) != list(range(len(shapes))):
        raise ValueError("nonconsecutive first-use shape indices")
    events = [(i, e) for i, e in enumerate(data["timestamped_events"])
              if integer(e["event"], "event") == 120]
    observed = Counter(integer(e["detail"], "detail") for _, e in events)
    if set(observed) - shapes.keys():
        raise ValueError("unknown enqueued shape")
    missing = set(shapes) - observed.keys()
    for i in missing:
        r = shapes[i]
        if r["path"] != 1 or r["commands"] != 1 or r["layer"] != 255 or r["matrix"] not in (10, 11, 12):
            raise ValueError("cannot place an untraced command")
    if sorted(shapes[i]["matrix"] for i in missing) != [10, 11, 12]:
        raise ValueError("capture must contain the known synchronous Engram/rank omissions")
    result, seen, next_shape = [], set(), 0

    def append(shape, basis):
        r = shapes[shape]
        result.append({"shape": shape, "mode": "cached" if r["cols"] <= 512 else "wide",
                       "rows": r["rows"], "cols": r["cols"], "matrix": r["matrix"],
                       "layer": r["layer"], "path": r["path"], "basis": basis})

    for enqueue, (event_index, event) in enumerate(events):
        if integer(event["id"], "enqueue id") != enqueue:
            raise ValueError("missing or reordered enqueue IDs")
        shape = integer(event["detail"], "shape")
        if shape not in seen:
            for skipped in range(next_shape, shape):
                if skipped not in missing or shapes[skipped]["matrix"] != 12:
                    raise ValueError("first-use shape order cannot place synchronous work")
                append(skipped, "SIM placement: first-use index between adjacent enqueues")
                seen.add(skipped)
            if shape < next_shape:
                raise ValueError("first-use shape order drift")
            next_shape = shape + 1
            seen.add(shape)
        append(shape, f"MEASURED-PHYS timestamped_events[{event_index}] event=120")
    for shape in range(next_shape, len(shapes)):
        if shape not in missing or shapes[shape]["matrix"] not in (10, 11):
            raise ValueError("unknown work after enqueued commands")
        append(shape, "VENDOR/DOC source: rank head after decoder loop")
    if Counter(r["shape"] for r in result) != Counter({i: r["commands"] for i, r in shapes.items()}):
        raise ValueError("reconstructed commands differ from captured counts")
    counts = {m: {u: 0 for u in UNITS} for m in MODES}
    for row in result:
        n = counts[row["mode"]]
        n["command"] += 1
        n["32row_chunk"] += row["rows"] // 32
        n["K64_group"] += (row["rows"] // 32) * (row["cols"] // 64)
    if sum(n["K64_group"] for n in counts.values()) != integer(data["total_groups"], "total_groups"):
        raise ValueError("capture total group mismatch")
    return result, counts, len(events)


def elision(source, counts):
    if source.get("schema_version") != 1:
        raise ValueError("unsupported source manifest")
    for key in ("source_sha256", "generated_sha256"):
        value = source[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"invalid source-manifest {key}")
    by_mode = {r["mode"]: r for r in source["branch_elision"]}
    if len(source["branch_elision"]) != 3 or set(by_mode) != {"generic", *MODES}:
        raise ValueError("source manifest requires generic/cached/wide")
    totals = {}
    for mode, row in by_mode.items():
        if not row.get("delay_slot_accounting"):
            raise ValueError("missing delay-slot accounting")
        values = {}
        for unit in UNITS:
            scalar = integer(row[f"removed_scalar_instructions_per_{unit}"], "scalar elision")
            taken = integer(row[f"removed_taken_branches_per_{unit}"], "branch elision")
            if taken > scalar or (mode == "generic" and (scalar or taken)):
                raise ValueError("inconsistent generic/elision counts")
            values[unit] = (scalar, taken)
        if mode != "generic":
            totals[mode] = {
                "scalar_instructions": sum(counts[mode][u] * values[u][0] for u in UNITS),
                "taken_branches": sum(counts[mode][u] * values[u][1] for u in UNITS),
                "per_execution_unit": {u: {"scalar": v[0], "taken_branch": v[1]} for u, v in values.items()},
                "delay_slots": row["delay_slot_accounting"],
            }
    return totals


def page_sizes(layout):
    if layout.get("schema_version") != 1 or layout.get("abi_version") != 1:
        raise ValueError("unsupported layout manifest")
    if layout["window"] != {"offset": 512, "size": 3584} or layout["resident"]["reserved_bytes"] != 512:
        raise ValueError("expected a 512-byte resident reservation and 3584-byte page window")
    pages = {}
    for page in layout["pages"]:
        mode = page["section"].removeprefix(".page_")
        if mode not in ("generic", *MODES) or mode in pages:
            raise ValueError("unknown or duplicate page")
        size = integer(page["bytes"], "linked page bytes", 1)
        if size % 8 or size > layout["window"]["size"]:
            raise ValueError("page not DMA aligned or exceeds its window")
        pages[mode] = size
    if set(pages) != {"generic", *MODES}:
        raise ValueError("all three linked pages are required")
    return pages


def scheduled_loads(order, policy, invalidations=()):
    previous = None if policy == "cold" else order[-1]["mode"]
    result = []
    for command, row in enumerate(order):
        if command in invalidations:
            previous = None
        if policy == "every_command" or row["mode"] != previous:
            result.append({"command_index": command, "mode": row["mode"]})
        previous = row["mode"]
    return result


def attention_sites(order):
    # g3_recipe.py:_runtime_pass places attention between Q/K/V and cached WO.
    # This is a conditional retained-resident integration, not a trained-ROM run.
    sites = [i for i, row in enumerate(order) if row["matrix"] == 3]
    if any(i == 0 or order[i]["mode"] != "cached" or order[i-1]["mode"] != "cached" for i in sites):
        raise ValueError("attention sensitivity requires cached-to-cached WO boundaries")
    return sites


def transfer_cost(prices, loads, generic_loads, prepare_ticks, extra_ticks):
    """Cancel shared reloads; both images get the same assumed CPU preparation."""
    result = {}
    opposite = {"count_ticks": "count_ticks", "low_count_ticks": "high_count_ticks",
                "high_count_ticks": "low_count_ticks"}
    for field, baseline_field in opposite.items():
        candidate = sum(max(0, prices[r["mode"]][field] - prepare_ticks) + extra_ticks for r in loads)
        baseline = generic_loads * max(0, prices["generic"][baseline_field] - prepare_ticks)
        result[field] = candidate - baseline
    return result


def fit_price(model, mode, size):
    fit = model.fit(mode)
    cells = model.measurements_for(mode)
    value = fit.predict_ticks(size)
    residuals = [(m.min_ticks - fit.predict_ticks(m.size_bytes),
                  m.max_ticks - fit.predict_ticks(m.size_bytes)) for m in cells]
    return {"count_ticks": value,
            "low_count_ticks": max(0, value + min(v[0] for v in residuals)),
            "high_count_ticks": value + max(v[1] for v in residuals),
            "domain": "within sampled size range" if min(m.size_bytes for m in cells) <= size <= max(m.size_bytes for m in cells) else "EXTRAPOLATED",
            "uncertainty": "SIM residual sensitivity from observed sample extrema; not a confidence interval",
            "receipts": list(fit.receipts)}


def v4_price(receipt, size):
    """Retain v4's larger halted apparatus as a separate sensitivity."""
    if receipt["tick_rate_hz"] != TICK_HZ:
        raise ValueError("v4 clock mismatch")
    cells = defaultdict(list)
    for row in receipt["pooled_cell_summaries"]:
        if row["cell"] == "halted_upload":
            cells[integer(row["parameters"]["size"], "v4 size", 1)].append(row)
    sizes = sorted(cells)
    if size < sizes[0] or size > sizes[-1]:
        raise ValueError("v4 sensitivity outside measured size range")
    low = max(n for n in sizes if n <= size)
    high = min(n for n in sizes if n >= size)
    def point(n):
        rows = cells[n]
        return (statistics.median(r["median_ticks"] for r in rows),
                min(r["min_ticks"] for r in rows), max(r["max_ticks"] for r in rows))
    a, b = point(low), point(high)
    weight = (size - low) / (high - low) if high != low else 0
    values = [x + weight * (y - x) for x, y in zip(a, b)]
    return {"count_ticks": values[0], "low_count_ticks": values[1], "high_count_ticks": values[2],
            "domain": "exact size" if low == high else "SIM linear interpolation",
            "bracketing_bytes": [low, high],
            "uncertainty": "SIM interpolation of order-cell median medians and sample extrema; larger v4 apparatus; no confidence bound",
            "receipts": [str(V4.relative_to(ROOT))]}


def estimate(args):
    capture = json.loads(args.capture.read_text())
    layout = json.loads(args.layout_manifest.read_text())
    source = json.loads(args.source_manifest.read_text())
    order, counts, enqueues = command_order(capture)
    totals = elision(source, counts)
    sizes = page_sizes(layout)
    model, v4 = ImemPageModel(), json.loads(V4.read_text())
    prices = {f"tick_{args.cost_mode}": {m: fit_price(model, args.cost_mode, n) for m, n in sizes.items()},
              "v4_halted_apparatus_sensitivity": {m: v4_price(v4, n) for m, n in sizes.items()}}
    scalar = sum(n["scalar_instructions"] for n in totals.values())
    taken = sum(n["taken_branches"] for n in totals.values())
    scenarios, schedules = [], {}
    attention = attention_sites(order)
    for policy in ("steady", "cold", "steady_attention", "every_command"):
        sites = attention if policy in ("steady_attention", "every_command") else []
        loads = scheduled_loads(order, "steady" if policy == "steady_attention" else policy, sites)
        generic_loads = len(sites) + int(policy == "cold")
        schedules[policy] = {"loads": len(loads), "by_mode": dict(Counter(r["mode"] for r in loads)),
            "generic_baseline_page_loads": generic_loads, "load_order": loads,
            "attention_invalidations": len(sites), "attention_before_command_indices": sites}
        for cost_name, cost in prices.items():
            transfer = transfer_cost(cost, loads, generic_loads, args.prepare_count_ticks, args.extra_load_count_ticks)
            for cycles in args.cycles_per_elided_instruction:
                compute_ms = (scalar * cycles + taken * args.additional_taken_branch_cycles) * 1000 / RSP_HZ
                dma_ms = transfer["count_ticks"] * 1000 / TICK_HZ
                scenarios.append({"schedule": policy, "cost_model": cost_name,
                    "exposed_rsp_cycles_per_removed_scalar_instruction": cycles,
                    "additional_rsp_cycles_per_removed_taken_branch": args.additional_taken_branch_cycles,
                    "compute_saving_ms_per_token": compute_ms,
                    "incremental_page_cost_ms_per_token": dma_ms,
                    "net_saving_ms_per_token": compute_ms - dma_ms,
                    "net_saving_sensitivity_ms_per_token": [compute_ms - transfer["high_count_ticks"] * 1000 / TICK_HZ,
                                                            compute_ms - transfer["low_count_ticks"] * 1000 / TICK_HZ]})
    fit = model.fit(args.cost_mode)
    return {"schema": "tensor64-g3-paging-estimate-v1", "evidence": "SIM / PROJECTION, not a physical speedup",
        "comparison": "cached/wide specialized pages versus SAME-unroll generic single image; zero unroll credit",
        "primary_schedule": "steady_attention",
        "scope": "SIM GEMV contribution under a retained-resident adapter with shared attention reloads cancelled; not full trained-ROM speed",
        "sources": {"estimator": provenance(Path(__file__)), "capture": provenance(args.capture), "layout_manifest": provenance(args.layout_manifest),
                    "source_manifest": provenance(args.source_manifest), "tick_model": provenance(ROOT / "codesign/tick_e2e/imem_paging.py"),
                    "v4": provenance(V4),
                    "fit_receipts": [provenance(ROOT / p) for p in model.fit(args.cost_mode).receipts]},
        "clock_domains": {"cpu_count_hz": TICK_HZ, "nominal_rsp_hz": RSP_HZ,
                          "pager_startup_dpc_per_count_observation": DPC_PER_TICK if args.cost_mode == "pager" else None,
                          "evidence": "VENDOR/DOC nominal clocks; captured Count/DPC domains stay distinct"},
        "capture": {"evidence": "MEASURED-PHYS counts; reconstructed synchronous placement is source-derived",
            "token_position": capture["capture_token_position"], "enqueued_commands": enqueues,
            "commands": len(order), "counts_by_mode": counts,
            "adjacent_mode_changes": sum(a["mode"] != b["mode"] for a, b in zip(order, order[1:])),
            "order_locators": ["g3_tick_bound_real_capture.json:instrumented.timestamped_events/matrix_counts",
                               "benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h:g3_edge_group_shape and g3_edge_command_submit",
                               "captured staged e2e_core.c:rank head follows decoder loop"], "command_order": order},
        "layout": {"evidence": "VENDOR/DOC linked build sizes", "resident_reserved_bytes": 512,
                   "page_window_bytes": 3584, "padded_page_bytes": sizes},
        "instruction_elision": {"evidence": "VENDOR/DOC source-derived dynamic counts, not cycle measurements",
            "by_mode": totals, "total_scalar_instructions": scalar, "total_taken_branches": taken,
            "unroll_saving_credited": 0, "source_sha256": source["source_sha256"],
            "generated_sha256": source["generated_sha256"]},
        "latency": {"evidence": "SIM calibrated from MEASURED-PHYS", "mode": args.cost_mode,
            "tick_fit_count_ticks": {"fixed": fit.fixed_ticks, "per_padded_byte": fit.ticks_per_byte},
            "prices": prices,
            "prepare_overlap_count_ticks_per_load": args.prepare_count_ticks,
            "extra_dispatch_count_ticks_per_load": args.extra_load_count_ticks},
        "schedules": schedules, "scenarios": scenarios,
        "attention_model": {"evidence": "VENDOR/DOC pass count; SIM retained-resident reload placement",
            "invalidations_per_token": len(attention),
            "source": "codesign/tick_e2e/g3_recipe.py:_runtime_pass, attention.pipeline then cached o GEMV",
            "policy": "Both generic and paged GEMV are displaced before each WO; attention image transfers are common and cancel. Paged reloads cached; generic reloads generic."},
        "candidate_b_state_elision_upper_bound": {"evidence": "SIM optional upper bound, separate from candidate A",
            "assumed_elisions_per_token": args.rspq_state_elisions_per_token,
            "assumed_count_ticks_per_elision": args.rspq_state_count_ticks,
            "saving_ms_per_token": args.rspq_state_elisions_per_token * args.rspq_state_count_ticks * 1000 / TICK_HZ,
            "automatic_imem_traffic_saving_credited": 0},
        "limitations": [
            "No end-to-end speedup measured; no absolute same-unroll baseline ms/token is available.",
            "Scalar issue savings use explicit sensitivity, including zero for full hiding; added taken-branch cost defaults to zero.",
            "Steady/cold isolate GEMV-only retention; primary steady_attention includes source-derived attention invalidations in both baselines. Every-command is a pessimistic sensitivity with the same known baseline attention reloads.",
            "Attention reload placement assumes a shared resident adapter and equal attention code transfers. That full trained-runtime adapter is not measured by this model.",
            "CPU activation-group-sum overlap defaults to zero; a nonzero input is assumed useful independent work, not measured overlap or a contention model.",
            "Tick halted fit uses the older page-probe apparatus; v4 raw halted intervals are a separate larger-apparatus sensitivity.",
            "Resident-pager and running-loader fits cover different intervals; select them only for an explicitly changed loader design.",
            "New CPU dispatch/cache operations and data-DMA contention are uncalibrated; the explicit extra-load input is zero unless supplied.",
            "Production rspq already swaps coarse suffixes. Candidate B receives no automatic instruction-traffic saving; state elision needs its own measured count and cost.",
            "Sample-extrema sensitivities and interpolation are not confidence intervals or guaranteed bounds."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-manifest", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--capture", type=Path, default=CAPTURE)
    parser.add_argument("--cost-mode", choices=("halted", "running", "pager"), default="halted")
    parser.add_argument("--cycles-per-elided-instruction", type=nonnegative, action="append")
    parser.add_argument("--additional-taken-branch-cycles", type=nonnegative, default=0.0)
    parser.add_argument("--prepare-count-ticks", type=nonnegative, default=0.0)
    parser.add_argument("--extra-load-count-ticks", type=nonnegative, default=0.0)
    parser.add_argument("--rspq-state-elisions-per-token", type=int, default=0)
    parser.add_argument("--rspq-state-count-ticks", type=nonnegative, default=0.0)
    args = parser.parse_args()
    if args.rspq_state_elisions_per_token < 0:
        parser.error("state elision count must be nonnegative")
    args.cycles_per_elided_instruction = args.cycles_per_elided_instruction or [0.0, 0.5, 1.0]
    try:
        result = estimate(args)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
