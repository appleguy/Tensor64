"""Check issue-order headroom for comparable public Tick schedules.

Use the same placement as the sweep and, for a routed model, the observed
median step. The CP-SAT bound is conditional on that specific task DAG.
"""
import argparse
import json
from pathlib import Path
import sys

from .cart_schedule import CART, RESOURCES
from .public_tick import MS, describe, issue_program, plans
from .resource_dag import ScheduleError, Task, schedule_tasks
from .tinybrain_replay import classify_cases
from .tinybrain_tick import simulate


def recover(row, records=None):
    """Reconstruct one point from the selected geometry, without searching."""
    model, ctx, bits, mode = (row[k] for k in ("model", "context", "head_bits", "mode"))
    if model == "tiny":
        routes = classify_cases(records, ctx, bits, policy=row["policy"])[row["p50_index"]]
        _, schedule = simulate(ctx, bits, routes, mode, return_schedule=True)
        # This producer has no external release dates. Its own routing,
        # staging and producer fences are carried in every span.
        tasks = [Task(s.name, s.end - s.start, s.resources, s.dependencies) for s in schedule.spans]
    else:
        graph, calls, memory = describe(model, ctx, bits, row["state_bits"] or 32)
        # Original whole-refill outputs used two banks whenever weights spilled.
        bank = row["sd_bank_bytes"]
        count = row.get("slots", 2 if bank else 0)
        if (type(count) is not int or count < 0 or bool(count) != bool(bank) or
                row.get("reserved_staging_bytes", count * bank) != count * bank):
            raise ValueError("replayed slot count differs from reserved staging")
        alternatives = plans(graph, calls, memory, rings=[row["ring_bytes"] >> 10],
                             slots=count, cart_limit=row.get("cart_limit_bytes", CART),
                             banks=[bank >> 10], skip_infeasible=True)
        match = next((p for p in alternatives if p[0]["streamed_head"] == row["streamed_head"]), None)
        if match is None:
            raise ValueError("replayed placement is infeasible")
        layout, (base, placement, _, _) = match
        if any(row[k] != v for k, v in layout.items()):
            raise ValueError("replayed placement differs from selected Tick result")
        tasks = list(issue_program(graph, base, layout, placement, mode))
    replay = schedule_tasks(tasks, RESOURCES)
    if abs(replay.makespan_ticks * MS - row["ms"]) > 1e-6:
        raise ValueError("replayed duration differs from selected Tick result")
    return tasks, replay


def check(row, records, seconds):
    from .cpsat_pipeline import solve_pipeline

    tasks, plan = recover(row, records)
    bound = max(plan.dependency_lower_bound_ticks, *plan.resource_busy_ticks.values())
    report = {k: row[k] for k in ("model", "context", "head_bits", "mode", "ms", "evidence")}
    if row["model"] != "tiny":
        report.update({k: row[k] for k in ("state_bits", "capacity_model", "cart_limit_bytes", "slots",
                                         "reserved_staging_bytes") if k in row})
    if row.get("policy"):
        report.update(policy=row["policy"], recorded_step=row["p50_index"])
    report.update(tasks=len(tasks), tick_bound_ms=bound * MS, solver_seconds=seconds)
    try:
        result = solve_pipeline(tasks, RESOURCES, time_limit_s=seconds, warm_start=True)
    except ScheduleError as exc:
        if str(exc) != "CP-SAT: UNKNOWN":
            raise
        report.update(status="UNKNOWN", bound_ms=bound * MS)
    else:
        report.update(status="OPTIMAL" if result.optimal else "FEASIBLE",
                      bound_ms=max(bound, result.bound_ticks) * MS,
                      solver_replay_ms=result.replay.makespan_ticks * MS)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--routes", help="Original router JSON, or - for stdin")
    parser.add_argument("--seconds", type=float, default=1.)
    parser.add_argument("--context", type=int, default=384)
    parser.add_argument("--head", type=int, default=8)
    parser.add_argument("--state-bits", type=int, choices=(16, 32),
                        help="select one recurrent state width (default includes both)")
    parser.add_argument("--mode", default="concurrent")
    args = parser.parse_args()
    records = None
    if args.routes:
        with (sys.stdin if args.routes == "-" else open(args.routes)) as stream:
            records = json.load(stream)["records"]
    desired = (args.context, args.head, args.mode)
    selected = [r for f in args.results for r in json.loads(f.read_text())
                if (r["context"], r["head_bits"], r["mode"]) == desired
                and (args.state_bits is None or r.get("state_bits") == args.state_bits)]
    if not selected:
        raise ValueError("no matching results")
    print(json.dumps([check(r, records, args.seconds) for r in selected]))


if __name__ == "__main__":
    main()
