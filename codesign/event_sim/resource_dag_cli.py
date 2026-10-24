"""Generic Tick-family resource schedule CLI. No ROM, PI policy or Sum changes.

Example:
  python -m codesign.event_sim.resource_dag_cli --spec life.json --out ./out
Default inputs contain explicit integer durations (SIM-UNVALIDATED).
Explicit opt-in rsp_pipe tasks derive an RSP duration (SIM-PIPE-UNVALIDATED).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

from .rsp_pipe import parse_listing, simulate, EVIDENCE as PIPE_EVIDENCE
from pathlib import Path

from .resource_dag import Task, chrome_trace, schedule_tasks


def evaluate_spec(spec: dict) -> tuple[dict, dict]:
    if spec.get("schema") != "tick.resource-dag.v1":
        raise ValueError("expected schema=tick.resource-dag.v1")
    if spec.get("evidence", "SIM-UNVALIDATED") != "SIM-UNVALIDATED":
        raise ValueError("resource DAG never accepts MEASURED-PHYS or validated labels")
    capacities = spec["capacities"]
    pipe_rows = {}
    def duration(item):
        if "rsp_pipe" not in item:
            return item["ticks"]
        if "ticks" in item:
            raise ValueError("rsp_pipe task cannot also declare ticks")
        if tuple(item.get("resources", [])) != ("rsp",):
            raise ValueError("rsp_pipe duration requires dedicated rsp resource")
        src = item["rsp_pipe"]
        if set(src) - {"listing", "repeat", "branch_target_aligned"}:
            raise ValueError("unknown rsp_pipe option")
        report = simulate(parse_listing(src["listing"]),
                          repeat=src.get("repeat", 1),
                          branch_target_aligned=src.get("branch_target_aligned", True))
        rate = spec["ticks_per_second"]
        if type(rate) is not int or rate < 1:
            raise ValueError("ticks_per_second must be positive integer")
        ticks = (report.cycles * rate + 62_500_000 - 1) // 62_500_000
        pipe_rows[item["name"]] = {**report.as_dict(), "tick_duration": ticks,
                                    "tick_rate_hz": rate, "rsp_clock_hz": 62_500_000,
                                    "conversion": "ceil(RSP cycles * Tick rate / 62500000)"}
        return ticks

    tasks = [Task(
        name=item["name"], ticks=duration(item),
        resources=tuple(item.get("resources", [])),
        depends_on=tuple(item.get("depends_on", [])),
        ready_tick=item.get("ready_tick", 0),
    ) for item in spec["tasks"]]
    run = schedule_tasks(tasks, capacities)
    if pipe_rows:
        run = replace(run, evidence=PIPE_EVIDENCE)
    result = {
        "schema": "tick.resource-dag.result.v1",
        "evidence": run.evidence,
        "calibration_status": ("RSP-PIPE-ESTIMATE; UNVALIDATED" if pipe_rows else
                               "USER-SUPPLIED-DURATIONS; NOT VERIFIED"),
        "configuration_name": spec.get("name", "unnamed"),
        "makespan_ticks": run.makespan_ticks,
        "dependency_lower_bound_ticks": run.dependency_lower_bound_ticks,
        "capacities": dict(run.capacity),
        "resource_busy_ticks": dict(run.resource_busy_ticks),
        "resource_utilization": dict(run.resource_utilization),
        "resource_wait_upper_bound_ticks": dict(run.resource_wait_ticks),
        "task_spans": [
            {
                "name": row.name, "start": row.start, "end": row.end,
                "wait_ticks": row.wait_ticks,
                "resources": list(row.resources),
                "depends_on": list(row.dependencies),
            }
            for row in run.spans
        ],
        "assumptions": spec.get("assumptions", []),
    }
    if pipe_rows:
        result["rsp_pipe_estimates"] = pipe_rows
    trace = chrome_trace(run, spec["ticks_per_second"],
                         title=spec.get("name", "Tick generic resource DAG"))
    return result, trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    result, trace = evaluate_spec(spec)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be empty to avoid overwriting evidence")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "schedule.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "evidence", "configuration_name", "makespan_ticks",
        "dependency_lower_bound_ticks", "resource_utilization")}, indent=2))


if __name__ == "__main__":
    main()
