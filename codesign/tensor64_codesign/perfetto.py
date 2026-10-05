"""Export Tensor64 predictions and ID-bound observations as Perfetto JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .chakra_plan import validate_chakra_plan
from .manifests import load_json


TRACE_EVENT_SCHEMA = "chrome_trace_event_json"
PREDICTION_PROVENANCE = "ANALYTICAL_PREDICTION"
SOURCE_PROVENANCE = {
    "physical": "PHYSICAL_MEASUREMENT",
    "ares": "EMULATOR_OBSERVATION",
}
CLOCK_DOMAINS = {
    "physical": "physical_console_cp0_count",
    "ares": "ares_guest_cp0_count",
}
RESOURCE_NAMES = {
    "cpu": "CPU",
    "rsp": "RSP",
    "pi_dma": "PI DMA",
    "sp_dma": "SP DMA",
    "rdram": "RDRAM",
    "rsp_dmem": "RSP DMEM",
    "rsp_imem": "RSP IMEM",
    "cartridge": "Cartridge",
}
LINEAGE_PREFIXES = {
    "model_revision_id": "t64:model_revision:v1:",
    "semantic_op_id": "t64:semantic_op:v1:",
    "layout_id": "t64:layout:v1:",
    "candidate_id": "t64:candidate:v1:",
    "mapping_id": "t64:mapping:v1:",
    "kernel_id": "t64:kernel:v1:",
    "hardware_profile_id": "t64:hardware_profile:v1:",
    "calibration_revision": "t64:calibration_revision:v1:",
    "plan_node_id": "t64:plan_node:v1:",
}


class PerfettoError(ValueError):
    """Raised when timing or provenance is insufficient for an honest trace."""


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise PerfettoError(f"{field} must be an integer >= {minimum}")
    return value


def _stable_id(value: Any, field: str) -> str:
    prefix = LINEAGE_PREFIXES[field]
    if not isinstance(value, str) or not value.startswith(prefix):
        raise PerfettoError(f"{field} is missing or is not a stable Tensor64 ID")
    return value


def _run_id(value: Any) -> str:
    if not isinstance(value, str) or not value.startswith("t64:run:v1:"):
        raise PerfettoError("run_id is missing or is not a stable Tensor64 ID")
    return value


def _ticks_to_us(ticks: int, ticks_per_second: int) -> float:
    # Chrome Trace Event JSON timestamps are microseconds. Three decimal places
    # retain nanosecond display precision while the exact CP0 counts remain in
    # the event arguments.
    return round(ticks * 1_000_000 / ticks_per_second, 3)


def _ticks_to_ns(ticks: int, ticks_per_second: int) -> int:
    return (ticks * 1_000_000_000 + ticks_per_second - 1) // ticks_per_second


def _pid(identity: str, reserved: set[int]) -> int:
    candidate = int(hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8], 16)
    candidate = 2 + candidate % 2_000_000_000
    while candidate in reserved:
        candidate += 1
    reserved.add(candidate)
    return candidate


def _thread_layout(
    intervals: list[dict[str, Any]], *, first_tid: int = 1
) -> tuple[dict[str, int], dict[str, int], dict[tuple[str, int], int]]:
    """Assign non-overlapping event lanes under readable resource tracks."""
    lanes: dict[str, list[int]] = defaultdict(list)
    assigned: dict[str, int] = {}
    for item in sorted(
        intervals,
        key=lambda row: (row["resource_id"], row["start"], row["end"], row["key"]),
    ):
        resource = item["resource_id"]
        available = next(
            (index for index, last_end in enumerate(lanes[resource]) if last_end <= item["start"]),
            None,
        )
        if available is None:
            available = len(lanes[resource])
            lanes[resource].append(item["end"])
        else:
            lanes[resource][available] = item["end"]
        item["lane"] = available
        assigned[item["key"]] = available

    resources = sorted(lanes)
    resource_tid = {resource: first_tid + index * 10_000 for index, resource in enumerate(resources)}
    lane_tid = {
        (resource, lane): resource_tid[resource] + lane
        for resource in resources
        for lane in range(len(lanes[resource]))
    }
    event_tid = {
        key: lane_tid[(item["resource_id"], item["lane"])]
        for item in intervals
        for key in (item["key"],)
    }
    return event_tid, resource_tid, lane_tid


def _track_metadata(pid: int, lane_tid: dict[tuple[str, int], int]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for (resource, lane), tid in sorted(lane_tid.items()):
        name = RESOURCE_NAMES.get(resource, resource.replace("_", " ").upper())
        if lane:
            name = f"{name} lane {lane + 1}"
        events.append({
            "ph": "M",
            "name": "thread_name",
            "pid": pid,
            "tid": tid,
            "args": {"name": name, "tensor64.resource_id": resource},
        })
    return events


def _process_metadata(pid: int, name: str, provenance: str) -> dict[str, Any]:
    return {
        "ph": "M",
        "name": "process_name",
        "pid": pid,
        "args": {"name": name, "tensor64.provenance": provenance},
    }


def _active_operation_counters(
    intervals: Iterable[dict[str, Any]],
    *,
    pid: int,
    resource_tid: dict[str, int],
    ticks_per_second: int,
    provenance: str,
) -> list[dict[str, Any]]:
    points: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for item in intervals:
        points[item["resource_id"]][item["start"]] += 1
        points[item["resource_id"]][item["end"]] -= 1
    events: list[dict[str, Any]] = []
    for resource, changes in sorted(points.items()):
        count = 0
        for tick in sorted(changes):
            count += changes[tick]
            events.append({
                "ph": "C",
                "name": "Tensor64 active operations",
                "cat": "tensor64.resource_occupancy",
                "pid": pid,
                "tid": resource_tid[resource],
                "ts": _ticks_to_us(tick, ticks_per_second),
                "args": {
                    "active_operations": count,
                    "tensor64.resource_id": resource,
                    "tensor64.provenance": provenance,
                },
            })
    return events


def _plan_lineage(plan: dict[str, Any], prediction: dict[str, Any]) -> dict[str, str]:
    plan_lineage = plan.get("lineage")
    prediction_lineage = prediction.get("lineage")
    if not isinstance(plan_lineage, dict) or not isinstance(prediction_lineage, dict):
        raise PerfettoError("plan and prediction must both carry lineage")
    output: dict[str, str] = {}
    for field in LINEAGE_PREFIXES:
        if field == "plan_node_id":
            continue
        plan_value = plan_lineage.get(field)
        prediction_value = prediction_lineage.get(field)
        if plan_value is None and prediction_value is None:
            continue
        if plan_value != prediction_value:
            raise PerfettoError(f"prediction lineage does not match plan for {field}")
        output[field] = _stable_id(plan_value, field)
    return output


def _dependency_edges(plan_node: dict[str, Any]):
    for dependency_kind, field in (("data", "data_deps"), ("control", "ctrl_deps")):
        for predecessor in plan_node.get(field, []):
            yield dependency_kind, predecessor


def _flow_id(namespace: str, *parts: str) -> str:
    payload = "\0".join((namespace, *parts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _flow_pair(
    *,
    name: str,
    flow_id: str,
    source_pid: int,
    source_tid: int,
    source_tick: int,
    target_pid: int,
    target_tid: int,
    target_tick: int,
    source_hz: int,
    target_hz: int,
    source_node_id: str,
    target_node_id: str,
    dependency_kind: str,
) -> list[dict[str, Any]]:
    common = {
        "cat": "tensor64.dependency",
        "name": name,
        "id": flow_id,
        "args": {
            "tensor64.dependency_kind": dependency_kind,
            "tensor64.from_plan_node_id": source_node_id,
            "tensor64.to_plan_node_id": target_node_id,
        },
    }
    return [
        {
            **common,
            "ph": "s",
            "pid": source_pid,
            "tid": source_tid,
            "ts": _ticks_to_us(source_tick, source_hz),
        },
        {
            **common,
            "ph": "f",
            "pid": target_pid,
            "tid": target_tid,
            "ts": _ticks_to_us(target_tick, target_hz),
        },
    ]


def _plan_node_args(
    *,
    node: dict[str, Any],
    lineage: dict[str, str],
    provenance: str,
    clock_domain: str,
    run_id: str | None,
) -> dict[str, Any]:
    attrs = node.get("attributes", {})
    args: dict[str, Any] = {
        "tensor64.provenance": provenance,
        "tensor64.plan_id": node.get("attributes", {}).get("tensor64.plan_id"),
        "tensor64.plan_node_id": node["plan_node_id"],
        "tensor64.event_kind": node["event_kind"],
        "tensor64.resource_id": node["resource_id"],
        "tensor64.raw_clock_domain": clock_domain,
    }
    for key, value in lineage.items():
        args[f"tensor64.{key}"] = value
    if run_id is not None:
        args["tensor64.run_id"] = run_id
    for key, value in attrs.items():
        if key.startswith("tensor64.") and isinstance(value, (str, int, float, bool)):
            args[key] = value
    return args


def _prediction_intervals(
    plan: dict[str, Any], prediction: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if prediction.get("plan_id") != plan.get("plan_id"):
        raise PerfettoError("prediction plan_id does not match the supplied Chakra plan")
    if prediction.get("source_kind") != "physical_calibration":
        raise PerfettoError("Perfetto prediction export requires physical primitive calibration")
    if prediction.get("clock_domain") != CLOCK_DOMAINS["physical"]:
        raise PerfettoError("prediction clock_domain must be physical N64 CP0")
    hz = _integer(prediction.get("ticks_per_second"), "prediction ticks_per_second", minimum=1)
    node_index = {node["plan_node_id"]: node for node in plan["nodes"]}
    predictions = prediction.get("nodes")
    if not isinstance(predictions, list):
        raise PerfettoError("prediction nodes must be a list")
    predicted_index: dict[str, dict[str, Any]] = {}
    intervals: list[dict[str, Any]] = []
    for row in predictions:
        if not isinstance(row, dict):
            raise PerfettoError("prediction node must be an object")
        node_id = _stable_id(row.get("plan_node_id"), "plan_node_id")
        if node_id not in node_index or node_id in predicted_index:
            raise PerfettoError(f"prediction has an unknown or duplicate plan_node_id {node_id}")
        node = node_index[node_id]
        if row.get("resource_id") != node["resource_id"] or row.get("event_kind") != node["event_kind"]:
            raise PerfettoError(f"prediction event identity differs from plan node {node_id}")
        starts = row.get("start_ticks", {})
        durations = row.get("duration_ticks", {})
        ends = row.get("end_ticks", {})
        for group, field in ((starts, "start_ticks"), (durations, "duration_ticks"), (ends, "end_ticks")):
            for bound in ("lower", "estimate", "upper"):
                _integer(group.get(bound), f"{node_id} {field}.{bound}")
            if group["lower"] > group["estimate"] or group["estimate"] > group["upper"]:
                raise PerfettoError(f"prediction {field} bounds are unordered for {node_id}")
        start = _integer(starts.get("estimate"), f"{node_id} estimated start")
        duration = _integer(durations.get("estimate"), f"{node_id} estimated duration", minimum=1)
        end = _integer(ends.get("estimate"), f"{node_id} estimated end")
        if end != start + duration:
            raise PerfettoError(f"prediction start + duration does not equal end for {node_id}")
        interval = {
            "key": node_id,
            "node_id": node_id,
            "node": node,
            "resource_id": node["resource_id"],
            "start": start,
            "end": end,
            "duration": duration,
            "ticks_per_second": hz,
            "prediction_row": row,
        }
        intervals.append(interval)
        predicted_index[node_id] = interval
    if set(predicted_index) != set(node_index):
        missing = sorted(set(node_index) - set(predicted_index))
        raise PerfettoError(f"prediction does not time every plan node: {missing[:3]}")
    return intervals, predicted_index


def _physical_intervals(
    plan: dict[str, Any],
    prediction: dict[str, Any],
    lineage: dict[str, str],
    records: Iterable[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    plan_nodes = {node["plan_node_id"]: node for node in plan["nodes"]}
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_node_per_run: set[tuple[str, str]] = set()
    run_clock: dict[str, tuple[str, str, int]] = {}
    counts = {"records_seen": 0, "records_without_plan_node_id": 0, "observed_events": 0}
    for record in records:
        counts["records_seen"] += 1
        if not isinstance(record, dict):
            raise PerfettoError("measurement record must be a JSON object")
        if record.get("record_type") != "tensor64.measurement":
            raise PerfettoError("Perfetto observations must be normalized tensor64.measurement records")
        raw = record.get("raw_fields", {})
        measurements = record.get("measurements", {})
        if not isinstance(raw, dict) or not isinstance(measurements, dict):
            raise PerfettoError("measurement raw_fields and measurements must be objects")
        top_level_node_id = record.get("plan_node_id")
        raw_node_id = raw.get("plan_node_id")
        if top_level_node_id is not None and raw_node_id is not None and top_level_node_id != raw_node_id:
            raise PerfettoError("measurement top-level and raw plan_node_id values disagree")
        node_id = top_level_node_id if top_level_node_id is not None else raw_node_id
        if node_id is None:
            counts["records_without_plan_node_id"] += 1
            continue
        node_id = _stable_id(node_id, "plan_node_id")
        node = plan_nodes.get(node_id)
        if node is None:
            raise PerfettoError(f"measurement references plan_node_id outside this plan: {node_id}")
        source_kind = record.get("source_kind")
        if source_kind not in SOURCE_PROVENANCE:
            raise PerfettoError(f"measurement {node_id} has unsupported source_kind")
        if record.get("clock_domain") != CLOCK_DOMAINS[source_kind]:
            raise PerfettoError(f"measurement {node_id} has a mismatched clock_domain")
        run_id = _run_id(record.get("run_id"))
        hz = _integer(record.get("ticks_per_second"), f"{node_id} ticks_per_second", minimum=1)
        clock_identity = (source_kind, record["clock_domain"], hz)
        if run_id in run_clock and run_clock[run_id] != clock_identity:
            raise PerfettoError(f"run {run_id} mixes clock domains or tick frequencies")
        run_clock[run_id] = clock_identity
        if (run_id, node_id) in seen_node_per_run:
            raise PerfettoError(f"run {run_id} has duplicate observations for plan node {node_id}")
        seen_node_per_run.add((run_id, node_id))
        for field, expected in lineage.items():
            if field in {"hardware_profile_id", "calibration_revision"}:
                continue
            top_level_value = record.get(field)
            raw_value = raw.get(field)
            if top_level_value is not None and raw_value is not None and top_level_value != raw_value:
                raise PerfettoError(f"measurement top-level and raw {field} values disagree")
            observed = top_level_value if top_level_value is not None else raw_value
            if observed is None:
                raise PerfettoError(f"measurement {node_id} is missing stable {field}")
            _stable_id(observed, field)
            if observed != expected:
                raise PerfettoError(f"measurement {node_id} does not match plan lineage for {field}")
        for field in ("hardware_profile_id", "calibration_revision"):
            top_level_value = record.get(field)
            raw_value = raw.get(field)
            if top_level_value is not None and raw_value is not None and top_level_value != raw_value:
                raise PerfettoError(f"measurement top-level and raw {field} values disagree")
            observed = top_level_value if top_level_value is not None else raw_value
            _stable_id(observed, field)
            if source_kind == "physical" and observed != lineage[field]:
                raise PerfettoError(f"physical measurement {node_id} does not match {field}")
        if source_kind == "physical":
            dimensions = record.get("hardware_profile_dimensions", {})
            if not isinstance(dimensions, dict) or dimensions.get("profile_binding_status") != "runtime_captured":
                raise PerfettoError(f"physical measurement {node_id} profile is not runtime-bound")
        capture = record.get("capture_provenance", {})
        if not isinstance(capture, dict):
            raise PerfettoError(f"measurement {node_id} capture_provenance must be an object")
        event_kind = raw.get("event_kind", record.get("event_kind"))
        if event_kind != node["event_kind"]:
            raise PerfettoError(f"measurement {node_id} event_kind does not match the plan")
        resource_id = raw.get("resource_id", record.get("resource_id"))
        if resource_id is not None and resource_id != node["resource_id"]:
            raise PerfettoError(f"measurement {node_id} resource_id does not match the plan")
        start = _integer(measurements.get("trace_start_ticks"), f"{node_id} trace_start_ticks")
        end = _integer(measurements.get("trace_end_ticks"), f"{node_id} trace_end_ticks")
        if end <= start:
            raise PerfettoError(f"measurement {node_id} has a non-positive trace interval")
        try:
            raw_start_text = raw["raw_start_counter"]
            raw_end_text = raw["raw_end_counter"]
            try:
                raw_start = int(raw_start_text, 0)
            except ValueError:
                raw_start = int(raw_start_text, 10)
            try:
                raw_end = int(raw_end_text, 0)
            except ValueError:
                raw_end = int(raw_end_text, 10)
        except (KeyError, TypeError, ValueError) as exc:
            raise PerfettoError(
                f"measurement {node_id} must preserve raw_start_counter and raw_end_counter"
            ) from exc
        if raw_start < 0 or raw_end < 0:
            raise PerfettoError(f"measurement {node_id} raw CP0 counters must be non-negative")
        uncertainty = measurements.get("trace_uncertainty_ticks")
        if uncertainty is not None:
            uncertainty = _integer(uncertainty, f"{node_id} trace_uncertainty_ticks")
        interval = {
            "key": node_id,
            "node_id": node_id,
            "node": node,
            "resource_id": node["resource_id"],
            "start": start,
            "end": end,
            "duration": end - start,
            "ticks_per_second": hz,
            "record": record,
            "raw_start_counter": raw_start,
            "raw_end_counter": raw_end,
            "uncertainty_ticks": uncertainty,
            "capture_state": capture.get("capture_state", "unknown"),
        }
        result[run_id].append(interval)
        counts["observed_events"] += 1
    return result, counts


def build_perfetto_trace(
    plan: dict[str, Any],
    prediction: dict[str, Any],
    measurement_records: Iterable[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a Perfetto-openable Chrome JSON trace with exact ID correlation.

    Physical rows are exported only when they carry a stable plan_node_id and
    an explicit run-relative CP0 interval. Rows without a plan-node identity
    are counted and left in the normalized evidence file; names and timestamps
    are never used to guess a join.
    """
    try:
        validate_chakra_plan(plan)
    except ValueError as exc:
        raise PerfettoError(f"invalid Chakra plan: {exc}") from exc
    lineage = _plan_lineage(plan, prediction)
    predicted, predicted_by_node = _prediction_intervals(plan, prediction)
    observations, observation_counts = _physical_intervals(
        plan, prediction, lineage, measurement_records
    )
    events: list[dict[str, Any]] = []
    reserved_pids = {1}

    # Predicted CPU/RSP/PI/SP event tracks.
    prediction_pid = 1
    pred_tid, pred_resource_tid, pred_lane_tid = _thread_layout(predicted)
    events.append(_process_metadata(
        prediction_pid,
        f"Tensor64 prediction {prediction.get('prediction_id', '')}",
        PREDICTION_PROVENANCE,
    ))
    events.extend(_track_metadata(prediction_pid, pred_lane_tid))
    for interval in predicted:
        node_id = interval["node_id"]
        row = interval["prediction_row"]
        hz = interval["ticks_per_second"]
        lower_duration = row["duration_ticks"]["lower"]
        estimate_duration = row["duration_ticks"]["estimate"]
        upper_duration = row["duration_ticks"]["upper"]
        start_bounds = row["start_ticks"]
        end_bounds = row["end_ticks"]
        uncertainty_ticks = max(
            estimate_duration - lower_duration,
            upper_duration - estimate_duration,
            start_bounds["estimate"] - start_bounds["lower"],
            start_bounds["upper"] - start_bounds["estimate"],
            end_bounds["estimate"] - end_bounds["lower"],
            end_bounds["upper"] - end_bounds["estimate"],
        )
        args = _plan_node_args(
            node=interval["node"],
            lineage=lineage,
            provenance=PREDICTION_PROVENANCE,
            clock_domain=prediction.get("clock_domain", "unknown"),
            run_id=None,
        )
        args.update({
            "tensor64.prediction_id": prediction.get("prediction_id"),
            "tensor64.prediction_status": prediction.get("prediction_status"),
            "tensor64.calibration_status": prediction.get("calibration_status"),
            "tensor64.contention_calibration_status": prediction.get("schedule_model", {}).get(
                "contention_calibration_status"
            ),
            "tensor64.predicted_start_ticks": interval["start"],
            "tensor64.predicted_start_ticks_lower": start_bounds["lower"],
            "tensor64.predicted_start_ticks_estimate": start_bounds["estimate"],
            "tensor64.predicted_start_ticks_upper": start_bounds["upper"],
            "tensor64.predicted_duration_ticks_lower": lower_duration,
            "tensor64.predicted_duration_ticks_estimate": estimate_duration,
            "tensor64.predicted_duration_ticks_upper": upper_duration,
            "tensor64.predicted_end_ticks": interval["end"],
            "tensor64.predicted_end_ticks_lower": end_bounds["lower"],
            "tensor64.predicted_end_ticks_estimate": end_bounds["estimate"],
            "tensor64.predicted_end_ticks_upper": end_bounds["upper"],
            "tensor64.ticks_per_second": hz,
            "tensor64.uncertainty_ns": _ticks_to_ns(uncertainty_ticks, hz),
            "tensor64.counter_kind": "predicted_cp0_equivalent_ticks",
        })
        events.append({
            "ph": "X",
            "cat": "tensor64.prediction",
            "name": interval["node"].get("name", interval["node"]["event_kind"]),
            "pid": prediction_pid,
            "tid": pred_tid[node_id],
            "ts": _ticks_to_us(interval["start"], hz),
            "dur": _ticks_to_us(interval["duration"], hz),
            "args": args,
        })
    pred_hz = prediction["ticks_per_second"]
    events.extend(_active_operation_counters(
        predicted,
        pid=prediction_pid,
        resource_tid=pred_resource_tid,
        ticks_per_second=pred_hz,
        provenance=PREDICTION_PROVENANCE,
    ))

    plan_nodes = {node["plan_node_id"]: node for node in plan["nodes"]}
    for target_id, target in plan_nodes.items():
        for dependency_kind, source_id in _dependency_edges(target):
            source = predicted_by_node[source_id]
            dest = predicted_by_node[target_id]
            events.extend(_flow_pair(
                name=f"{dependency_kind} dependency",
                flow_id=_flow_id("prediction", source_id, target_id, dependency_kind),
                source_pid=prediction_pid,
                source_tid=pred_tid[source_id],
                source_tick=source["end"],
                target_pid=prediction_pid,
                target_tid=pred_tid[target_id],
                target_tick=dest["start"],
                source_hz=pred_hz,
                target_hz=pred_hz,
                source_node_id=source_id,
                target_node_id=target_id,
                dependency_kind=dependency_kind,
            ))

    # Physical and emulator observations remain separate processes per run.
    observed_indexes: dict[str, dict[str, dict[str, Any]]] = {}
    observed_thread_ids: dict[str, dict[str, int]] = {}
    observed_pid_by_run: dict[str, int] = {}
    for run_id, intervals in sorted(observations.items()):
        record_kind = intervals[0]["record"]["source_kind"]
        provenance = SOURCE_PROVENANCE[record_kind]
        pid = _pid(run_id, reserved_pids)
        observed_pid_by_run[run_id] = pid
        thread_ids, resource_tid, lane_tid = _thread_layout(intervals)
        observed_thread_ids[run_id] = thread_ids
        by_node: dict[str, dict[str, Any]] = {}
        for interval in intervals:
            if interval["node_id"] in by_node:
                raise PerfettoError(f"run {run_id} has ambiguous duplicate plan-node observations")
            by_node[interval["node_id"]] = interval
        observed_indexes[run_id] = by_node
        events.append(_process_metadata(
            pid,
            f"Tensor64 {record_kind} run {run_id.rsplit(':', 1)[-1]}",
            provenance,
        ))
        events.extend(_track_metadata(pid, lane_tid))
        for interval in intervals:
            record = interval["record"]
            node = interval["node"]
            hz = interval["ticks_per_second"]
            args = _plan_node_args(
                node=node,
                lineage=lineage,
                provenance=provenance,
                clock_domain=record["clock_domain"],
                run_id=run_id,
            )
            args.update({
                "tensor64.capture_state": interval["capture_state"],
                "tensor64.hardware_profile_id": record["hardware_profile_id"],
                "tensor64.calibration_revision": record.get("calibration_revision"),
                "tensor64.event_index": record.get("event_index"),
                "tensor64.trace_start_ticks": interval["start"],
                "tensor64.trace_end_ticks": interval["end"],
                "tensor64.ticks_per_second": hz,
                "tensor64.raw_start_counter": interval["raw_start_counter"],
                "tensor64.raw_end_counter": interval["raw_end_counter"],
                "tensor64.counter_kind": f"{record_kind}_raw_cp0_counters",
                "tensor64.capture_provenance": record.get("capture_provenance", {}),
                "tensor64.hardware_profile_dimensions": record.get("hardware_profile_dimensions", {}),
                "tensor64.raw_fields": record.get("raw_fields", {}),
                "tensor64.measurements": record.get("measurements", {}),
            })
            uncertainty = interval["uncertainty_ticks"]
            args["tensor64.uncertainty_known"] = uncertainty is not None
            if uncertainty is not None:
                args["tensor64.uncertainty_ns"] = _ticks_to_ns(uncertainty, hz)
            events.append({
                "ph": "X",
                "cat": f"tensor64.{record_kind}",
                "name": node.get("name", node["event_kind"]),
                "pid": pid,
                "tid": thread_ids[interval["node_id"]],
                "ts": _ticks_to_us(interval["start"], hz),
                "dur": _ticks_to_us(interval["duration"], hz),
                "args": args,
            })
        events.extend(_active_operation_counters(
            intervals,
            pid=pid,
            resource_tid=resource_tid,
            ticks_per_second=intervals[0]["ticks_per_second"],
            provenance=provenance,
        ))

    # Correlate physical dependency flows only within a run and by plan-node ID.
    for run_id, by_node in observed_indexes.items():
        thread_ids = observed_thread_ids[run_id]
        pid = observed_pid_by_run[run_id]
        for target_id, target in plan_nodes.items():
            dest = by_node.get(target_id)
            if dest is None:
                continue
            for dependency_kind, source_id in _dependency_edges(target):
                source = by_node.get(source_id)
                if source is None:
                    continue
                events.extend(_flow_pair(
                    name=f"{dependency_kind} dependency",
                    flow_id=_flow_id(run_id, source_id, target_id, dependency_kind),
                    source_pid=pid,
                    source_tid=thread_ids[source_id],
                    source_tick=source["end"],
                    target_pid=pid,
                    target_tid=thread_ids[target_id],
                    target_tick=dest["start"],
                    source_hz=source["ticks_per_second"],
                    target_hz=dest["ticks_per_second"],
                    source_node_id=source_id,
                    target_node_id=target_id,
                    dependency_kind=dependency_kind,
                ))

    # Chrome JSON metadata events have no timestamp. Sort them before timeline
    # events, then retain deterministic ordering for equal timestamps.
    events.sort(key=lambda event: (
        -1.0 if event["ph"] == "M" else event.get("ts", 0.0),
        {"M": 0, "s": 1, "X": 2, "C": 3, "f": 4}.get(event["ph"], 5),
        event.get("pid", 0),
        event.get("tid", 0),
        event.get("name", ""),
    ))
    summary = {
        "format": TRACE_EVENT_SCHEMA,
        "time_unit": "microseconds_with_nanosecond_precision",
        "prediction_events": len(predicted),
        "observed_events": observation_counts["observed_events"],
        "observation_runs": len(observations),
        "records_seen": observation_counts["records_seen"],
        "records_without_plan_node_id": observation_counts["records_without_plan_node_id"],
        "dependency_flow_pairs": sum(event["ph"] == "s" for event in events),
        "correlation_key": "t64:plan_node:v1: stable ID",
        "clock_matching_used": False,
    }
    return events, summary


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PerfettoError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise PerfettoError(f"measurement at {path}:{line_number} is not an object")
            records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="Tensor64 Chakra plan JSON")
    parser.add_argument("--prediction", required=True, help="Tensor64 scheduler prediction JSON")
    parser.add_argument("--records", help="optional normalized measurement JSONL")
    parser.add_argument("--output", required=True, help="Perfetto-openable Chrome trace JSON")
    args = parser.parse_args(argv)
    try:
        plan = load_json(args.plan)
        prediction = load_json(args.prediction)
        records = _load_jsonl(args.records) if args.records else []
        trace_events, summary = build_perfetto_trace(plan, prediction, records)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(trace_events, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "output": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
