"""Lossless lever8 merged CPU evidence -> conditional Tick graph service candidates.

Only directly matching per-token call geometry can price an event. A CPU call
span is an *instrumented, possibly IRQ-preempted* bracket, not exclusive device
utilization. It never certifies the graph, updates the baseline catalog, or
fits any residual to the physical token wall.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

from .inventory import Quantity
from .merge_tick_evidence import merge

# Exact G3 source callback boundaries, compared with 128-token counts below.
# Other classes (submit, syncpoint, flush, q6, cache) are unsegmented mixtures
# of different runtime callsites/geometry, and cannot be applied by division.
EXACT_OPERATIONS = {
    "ordered_softmax_quant": "softmax_quant_cpu",
    "checked_ordered_add": "value_ordered_reduce_cpu",
}
# Documented *provisional* mappings withheld until per-callsite/shape capture.
UNRESOLVED_OPERATIONS = {
    "rsp_submit": "rsp_submit_cpu",
    "rsp_syncpoint_issue": "rsp_syncpoint_issue_cpu",
    "rsp_flush": "rsp_flush_cpu",
    "q6_to_float": "expert_q6_convert_cpu",
    "cache_writeback": "cache_cpu",
    "cache_invalidate": "cache_cpu",
    "cache_writeback_invalidate": "cache_cpu",
}
TIMED_TOKENS = 128
CP0_TICKS_PER_MS = 46875


def verified_merge(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    expected = json.loads(raw)
    if expected.get("schema") != "g3-tick-multicapture-prices-v1":
        raise ValueError("unexpected physical evidence schema")
    inputs = [Path(x["path"]) for x in expected.get("captures", [])]
    if len(inputs) != 6 or len(set(inputs)) != 6:
        raise ValueError("need six distinct raw capture references")
    rebuilt = merge(inputs)
    for field in ("route", "cpu_class_candidates", "captures",
                  "cpu_class_coverage_mask", "capture_count", "status"):
        if rebuilt[field] != expected.get(field):
            raise ValueError("merged evidence diverges from raw 128/128 physical captures: "+field)
    if expected.get("certified") is not False:
        raise ValueError("cannot treat diagnostic captures as a certificate")
    return rebuilt, sha256(raw).hexdigest()


def price_measured_cpu(graph, existing_prices: dict, path: Path) -> tuple[dict, dict]:
    """Add strongly matched CPU conditional candidates, preserve unsupported."""
    data, digest = verified_merge(path)
    events_by_operation: dict[str, list] = {}
    for e in graph.events:
        if e.service_ref is not None:
            events_by_operation.setdefault(e.operation, []).append(e)
    candidates = dict(existing_prices)
    priced_groups = []
    withheld = []
    for operation, cls in EXACT_OPERATIONS.items():
        # Geometry is checked against every service event of the class, including
        # ones the catalog already prices (a04f3a41 prices G3 ordered_softmax_quant).
        all_for_class = events_by_operation.get(operation, [])
        candidates_for_class = [e for e in all_for_class if e.id not in existing_prices]
        observed = data["cpu_class_candidates"][cls]
        service = observed["service_aggregate"]
        physical_calls = service["calls"]
        model_calls = len(all_for_class)
        if model_calls * TIMED_TOKENS != physical_calls:
            raise ValueError(f"{operation} not same call geometry: model={model_calls}, "
                             f"physical per token={physical_calls / TIMED_TOKENS}")
        if not candidates_for_class:
            continue  # class already priced by the catalog; nothing left to condition
        ticks = int(service["ticks"])
        if ticks <= 0 or type(physical_calls) is not int or physical_calls <= 0:
            raise ValueError(f"{cls} invalid physical aggregate")
        # The clock bracket includes read/emit overhead and can be IRQ-preempted.
        # The source remains the actual matched ROM/physical receipt.
        per = ceil(ticks / physical_calls)
        if per <= 0:
            raise ValueError("positive service collapsed to zero")
        q = Quantity(per, "cp0_tick", "PHYS-CPU-BRACKET-CONDITIONAL",
                     observed["capture"],
                     f"actual {physical_calls} calls/128 tokens, matched to {model_calls} {operation} graph events/token",
                     "Not exclusive when interrupted; instrumented class mean; location-specific variation unmeasured")
        for e in candidates_for_class:
            if e.resources != ("cpu",):
                raise ValueError(f"CPU candidate would price other resource: {e.id}")
            candidates[e.id] = q
        priced_groups.append({"operation": operation, "class": cls,
                              "model_calls_per_token": model_calls,
                              "physical_calls_per_token": physical_calls // TIMED_TOKENS,
                              "events_conditionally_priced": model_calls,
                              "ticks_per_event": per,
                              "ms_per_token_if_serial": model_calls * per / CP0_TICKS_PER_MS,
                              "source": observed["capture"], "exclusive": False})
    for operation, cls in UNRESOLVED_OPERATIONS.items():
        service=data["cpu_class_candidates"][cls]["service_aggregate"]
        model_calls=sum(1 for e in events_by_operation.get(operation, []) if e.id not in candidates)
        obs_calls=service["calls"] / TIMED_TOKENS
        withheld.append({"operation": operation, "class": cls, "model_unpriced_calls": model_calls,
                         "physical_calls_per_token_all_callsites": obs_calls,
                         "reason": ("aggregate covers mixed sites and cache geometries; cannot distribute "
                                    "a class mean over different graph operation sites without bias"),
                         "conditionally_priced": 0})
    # RSP wait has CPU-observed inclusive wall: not CPU service. A route
    # publication is a timestamp, not a timed dispatch, so leave it unpriced.
    route = data["route"]
    from .route_ownership_evidence import analyze as analyze_route
    raw_route=Path(route["capture"]).parents[1] / "guest_usb.log"
    route_causality=analyze_route(raw_route)
    if (route_causality["route_publications"]!=route["route_publications"] or
        route_causality["gap_count"] <= 0):
        raise ValueError("route source not reconciled with merged lossless ledger")
    note = {"source": str(path), "sha256": digest,
            "capture_count": len(data["captures"]),
            "all_128_t75_and_255_guards_verified": True,
            "route": route,
            "route_causality": {
                "source":str(raw_route),
                "gap_count":route_causality["gap_count"],
                "intervals_ms_by_sampled_cause":route_causality["intervals_ms_by_sampled_cause"],
                "max_eligibility_observation_to_issue_ms":route_causality["max_eligibility_observation_to_issue_ms"],
                "no_variant_specific_rear_occupancy":True,
                "publication_age_is_not_wait":True,
                "device_exclusive_gap_price":None,
            },
            "physical_source_classes": sorted(data["cpu_class_candidates"]),
            "priced_groups": priced_groups, "withheld_groups": withheld,
            "new_conditional_events": sum(g["events_conditionally_priced"] for g in priced_groups),
            "unsupported_routestamp_price": ["route_publish", "physical_pi_busy"],
            "unsupported_inclusive_wait": "rsp_sync_wait_inclusive",
            "method": "per-class physical total ticks / call count; EXACT graph calls per 128 tokens only",
            "physical_cpu_exclusive_utilization_percent": None,
            "phys_rsp_sp_dma_exclusive_utilization_percent": None,
            "certificate_valid": False}
    return candidates, note
