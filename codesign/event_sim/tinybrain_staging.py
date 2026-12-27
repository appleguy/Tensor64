"""Matched early-SD replay of TinyBrainBot Think c128 Tick step 311."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .cart_schedule import EarlySD, RESOURCES, StagedRead, early_issue, staging_metrics
from .resource_dag import Task, schedule_tasks
from .tinybrain_tick import EXPERT, SD_BYTES, TICK_HZ, expert_slabs, geometry

REFERENCE_TICKS = 63_959_180


def recorded_tasks(trace):
    """Check the pinned step and preserve its original declaration order."""
    metadata = trace["metadata"]
    if (metadata["ticks_per_second"], metadata["makespan_ticks"]) != (TICK_HZ, REFERENCE_TICKS):
        raise ValueError("expected the pinned c128 Think step 311 trace")
    events = trace["traceEvents"]
    tracks = {(e["pid"], e["tid"]): e["args"]["name"] for e in events
              if e["ph"] == "M" and e["name"] == "thread_name"}
    work = [e for e in events if e["ph"] == "X"]
    tasks = [Task(e["name"], round(e["dur"] * TICK_HZ / 1e6),
                  (tracks[e["pid"], e["tid"]],), tuple(e["args"]["dependencies"])) for e in work]
    original = schedule_tasks(tasks, RESOURCES)
    if (original.makespan_ticks != metadata["makespan_ticks"]
            or any(span.start != round(event["ts"] * TICK_HZ / 1e6)
                   for span, event in zip(original.spans, work, strict=True))):
        raise ValueError("unable to reproduce the original task schedule")

    cold = {task.name for task in tasks if task.resources == ("sd",)}
    if len(cold) != 24:
        raise ValueError("expected 24 routed SD misses")
    return tasks, original


def staged_inputs(tasks, *, tail_tiles=None):
    """Exchange whole SD dependencies for reader extents and router gates."""
    cold = [task.name for task in tasks if task.resources == ("sd",)]
    last_cold = {name.split(".")[0]: name for name in cold}
    batches = []
    for name in cold:
        expert = name.removesuffix(".sd")
        router = expert.split(".")[0] + ".router"
        end, readers = 0, []
        for matrix in EXPERT:
            tail = tail_tiles if last_cold[expert.split(".")[0]] == name else None
            for index, (size, _) in enumerate(expert_slabs(matrix, tail)):
                end += size
                readers.append((f"{expert}.{matrix.name}.{index}.pi", end))
        batches.append(StagedRead(name, SD_BYTES, tuple(readers), (router,)))

    removed = set(cold)
    base = [replace(task, depends_on=tuple(dep for dep in task.depends_on if dep not in removed))
            for task in tasks if task.name not in removed]
    return base, batches


def compare(trace, job_kib=(32, 64, 128)):
    """Preserve the trace's task declaration order and every non-SD edge."""
    tasks, original = recorded_tasks(trace)
    base, batches = staged_inputs(tasks)
    ms = 1000 / TICK_HZ
    reference = {span.name: span for span in original.spans}
    pi_order = [task.name for task in base if task.resources == ("pi",)]
    rows = []
    for kib in job_kib:
        for prefix in (False, True):
            policy = EarlySD(2, SD_BYTES, job_bytes=kib << 10, prefix=prefix)
            program, leases, ready = early_issue(base, batches, policy)
            plan = schedule_tasks(program, RESOURCES)
            spans = {span.name: span for span in plan.spans}
            if sorted(pi_order, key=lambda name: spans[name].start) != pi_order:
                raise ValueError("projection PI order changed")
            metrics = staging_metrics(base, plan, leases, ready)
            per_expert = []
            for batch in batches:
                router = batch.address_after[0]
                first = {role: next(name for name, _ in batch.readers if f".{role}." in name)
                         for role in ("gate", "up", "down")}
                per_expert.append(dict(
                    task=batch.name, router_ms=spans[router].end * ms,
                    first_pi_after_router_ms={role: (spans[name].start - spans[router].end) * ms
                                              for role, name in first.items()},
                    reference_first_pi_after_router_ms={
                        role: (reference[name].start - reference[router].end) * ms
                        for role, name in first.items()}))
            rows.append(dict(job_kib=kib, release="prefix" if prefix else "full",
                             elapsed_ticks=plan.makespan_ticks, elapsed_ms=plan.makespan_ticks * ms,
                             pi_release_wait_ms=metrics["pi_release_wait_ticks"] * ms,
                             sd_service_ms=plan.resource_busy_ticks["sd"] * ms,
                             checked_leases=len(leases), experts=per_expert))
    return dict(step=311, reference_ticks=original.makespan_ticks, reference_ms=original.makespan_ticks * ms,
                context=128, head_bits=8, layout=geometry(128, 8), slots=2, slot_bytes=SD_BYTES,
                cold_experts=len(batches), results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="saved c128 W8 concurrent Think trace")
    parser.add_argument("--job-kib", type=int, nargs="+", default=(32, 64, 128))
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.trace.read_text()), args.job_kib), indent=2))
