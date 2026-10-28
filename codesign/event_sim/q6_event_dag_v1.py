"""Structural Tick event DAG for the production-Q6 multi-position probe.

This describes the timed eight-command path without assigning unmeasured
durations. It is intentionally not a predictor and cannot emit SIM-TICK.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable


MS = (1, 2, 4, 8)
SCHEDULES = ("A", "S", "N")
PLAN_PATH = Path(__file__).with_name("q6_multiposition_event_plan_v1.json")


@dataclass(frozen=True)
class Event:
    id: str
    kind: str
    resource: str
    depends_on: tuple[str, ...]
    cost_key: str
    duration_ticks: int | None = None
    direction: str | None = None
    size_bytes: int | None = None
    address: str | None = None
    macs: int | None = None


def _event(events: list[Event], **kwargs) -> str:
    event = Event(**kwargs)
    if any(existing.id == event.id for existing in events):
        raise ValueError(f"duplicate event {event.id}")
    events.append(event)
    return event.id


def expand(m: int, schedule: str) -> tuple[Event, ...]:
    """Expand one exact probe schedule into dependency events with unknown costs."""
    if m not in MS or schedule not in SCHEDULES:
        raise ValueError("unsupported Q6 M or schedule")
    events: list[Event] = []
    submits: list[str] = []
    returns: list[str] = []
    prior_submit = ()
    prior_return = ()

    for g in range(8):
        submit = _event(events, id=f"cpu.submit.{g}", kind="rspq_submit",
                        resource="cpu", depends_on=prior_submit,
                        cost_key="rspq.cpu_submit")
        submits.append(submit)
        dispatch = _event(events, id=f"rsp.dispatch.{g}", kind="rspq_dispatch",
                           resource="rspq_fifo", depends_on=(submit,) + prior_return,
                           cost_key="rspq.dispatch")
        cursor = dispatch

        output_completions: list[str] = []

        def dma(tag: str, direction: str, size: int, address: str,
                predecessor: str, *, output_async: bool = False) -> str:
            issue = _event(events, id=f"{tag}.issue", kind="sp_dma_issue",
                           resource="rsp", depends_on=(predecessor,),
                           cost_key="sp_dma.issue", direction=direction,
                           size_bytes=size, address=address)
            service = _event(events, id=f"{tag}.service", kind="sp_dma_service",
                             resource="sp_dma_engine", depends_on=(issue,),
                             cost_key="sp_dma.service", direction=direction,
                             size_bytes=size, address=address)
            complete = _event(events, id=f"{tag}.complete", kind="sp_dma_complete",
                              resource="rsp", depends_on=(service,),
                              cost_key="sp_dma.complete", direction=direction,
                              size_bytes=size, address=address)
            if output_async:
                output_completions.append(complete)
            return issue if output_async else complete

        if g == 0 and schedule != "N":
            cursor = dma(f"g{g}.metadata", "RDRAM_TO_DMEM", 64 + 32 * m,
                         "metadata_phys24 + 0", cursor)

        compute_ids: list[str] = []
        if schedule == "A":
            cursor = dma(f"g{g}.weight", "RDRAM_TO_DMEM", 1024,
                         f"codes_phys24 + {1024 * g}", cursor)
            cursor = dma(f"g{g}.activation", "RDRAM_TO_DMEM", 128 * m,
                         f"act_groups_phys24 + {g * 1024}", cursor)
            for p in range(m):
                compute_ids.append(_event(
                    events, id=f"g{g}.compute.p{p}", kind="q6_compute_group",
                    resource="rsp", depends_on=(cursor,) + tuple(compute_ids[-1:]),
                    cost_key="q6.compute_group", macs=2048))
            cursor = compute_ids[-1]
        elif schedule == "S":
            for p in range(m):
                cursor = dma(f"g{g}.p{p}.weight", "RDRAM_TO_DMEM", 1024,
                             f"codes_phys24 + {1024 * g}", cursor)
                cursor = dma(f"g{g}.p{p}.activation", "RDRAM_TO_DMEM", 128,
                             f"act_groups_phys24 + {g * 1024 + p * 128}", cursor)
                cursor = _event(
                    events, id=f"g{g}.compute.p{p}", kind="q6_compute_group",
                    resource="rsp", depends_on=(cursor,), cost_key="q6.compute_group",
                    macs=2048)
                compute_ids.append(cursor)
        elif g == 0:
            cursor = _event(events, id="g0.zero_output", kind="q6_zero_output",
                            resource="rsp", depends_on=(cursor,),
                            cost_key="q6.zero_output", size_bytes=128 * m,
                            address="output_planes_phys24 + 0")

        if g == 7:
            low_issue = dma("output.low", "DMEM_TO_RDRAM", 64 * m,
                            "output_planes_phys24 + 0", cursor, output_async=True)
            high_issue = dma("output.high", "DMEM_TO_RDRAM", 64 * m,
                             f"output_planes_phys24 + {64 * m}", low_issue,
                             output_async=True)
            cursor = _event(events, id="output.wait_idle", kind="sp_dma_wait_idle",
                            resource="rsp", depends_on=(high_issue,) + tuple(output_completions),
                            cost_key="sp_dma.wait_idle")

        returned = _event(events, id=f"rsp.return.{g}", kind="rspq_command_return",
                          resource="rspq_fifo", depends_on=(cursor,),
                          cost_key="rspq.command_return")
        returns.append(returned)
        prior_return = (returned,)
        prior_submit = (submit,)

    flush = _event(events, id="cpu.flush", kind="rspq_flush", resource="cpu",
                   depends_on=(submits[-1],), cost_key="rspq.flush")
    _event(events, id="cpu.wait", kind="rspq_wait", resource="cpu",
           depends_on=(flush, returns[-1]), cost_key="rspq.wait")
    _validate_dag(events)
    return tuple(events)


def _validate_dag(events: Iterable[Event]) -> None:
    rows = {event.id: event for event in events}
    if len(rows) != len(tuple(events)):
        raise ValueError("duplicate event id")
    done: set[str] = set()
    pending = set(rows)
    while pending:
        ready = {name for name in pending
                 if all(parent in rows and parent in done
                        for parent in rows[name].depends_on)}
        if not ready:
            raise ValueError("event DAG has an unresolved dependency or cycle")
        done.update(ready)
        pending.difference_update(ready)


def plan() -> dict:
    return {
        "schema": "tensor64.q6-tick-event-plan.v1",
        "candidate": "RSP 32x512 production-Q6 multi-position",
        "status": "NOT_REGISTERABLE",
        "registration_eligible": False,
        "timer": {
            "counter": "modular CP0 Count",
            "start": "before the first of eight rspq_write submissions",
            "end": "after rspq_flush and rspq_wait; final command waits for both output SP-DMAs",
        },
        "event_graph_templates": {
            "expansion_source": "q6_event_dag_v1.py:expand(m,schedule)",
            "M_values": list(MS),
            "command_count": 8,
            "common": [
                "CPU submits commands 0..7 in order; each RSP dispatch depends on its submit and the previous command return.",
                "CPU flush depends on submit 7; CPU wait depends on flush and return 7.",
                "Each command returns only after its synchronous input path; command 7 returns after output DMAWaitIdle.",
            ],
            "A": [
                "Command 0: metadata DMA (64+32*M bytes); each command g: weight DMA from codes+1024*g (1024 bytes), activation DMA from act_groups+1024*g (128*M bytes), then M serial compute-group events (2048 MAC each).",
                "Command 7: issue low and high output DMAs (64*M bytes each), then join both completions at DMAWaitIdle.",
            ],
            "S": [
                "Command 0: metadata DMA (64+32*M bytes); each group g repeats M serial weight DMA (codes+1024*g, 1024 bytes), activation DMA (act_groups+1024*g+128*p, 128 bytes), and compute-group (2048 MAC) events.",
                "Command 7: issue low and high output DMAs (64*M bytes each), then join both completions at DMAWaitIdle.",
            ],
            "N": [
                "Command 0 zeros the 128*M-byte output; all eight commands skip input DMA and compute.",
                "Command 7 issues low and high output DMAs (64*M bytes each), then joins both completions at DMAWaitIdle.",
            ],
            "addresses": "DMA nodes include exact symbolic PhysicalAddr base plus byte offset. The linked main-Q6 BSS map supplies the exact expected PhysicalAddr24 tuple; DMA service remains unpriced for that tuple/address class.",
        },
        "cost_coverage": [
            {"key": "rspq.cpu_submit", "status": "UNPRICED", "reason": "no measured Q6 CPU issue cost or overlap bound"},
            {"key": "rspq.dispatch", "status": "UNPRICED", "reason": "no measured eight-command dispatch/FIFO service"},
            {"key": "rspq.flush", "status": "UNPRICED", "reason": "no measured Q6 flush boundary cost"},
            {"key": "rspq.wait", "status": "UNPRICED", "reason": "no measured wait cost through final output drain"},
            {"key": "sp_dma.service", "status": "ANCHOR_NOT_TRANSFERABLE", "reason": "existing PHYS terms cover selected payload sizes in a different command/queue context, not these addresses and synchronous schedule"},
            {"key": "sp_dma.issue", "status": "UNPRICED", "reason": "no calibrated direction/size issue and queue-full behavior for the candidate schedule"},
            {"key": "sp_dma.complete", "status": "UNPRICED", "reason": "no validated DMA busy/full completion ordering for this command stream"},
            {"key": "sp_dma.wait_idle", "status": "UNPRICED", "reason": "no validated busy/full completion or two-output drain model"},
            {"key": "rspq.command_return", "status": "UNPRICED", "reason": "no measured command-return cost for the production-Q6 path"},
            {"key": "q6.compute_group", "status": "UNPRICED", "reason": "no physical duration bound for the exact built production-Q6 group command"},
            {"key": "q6.zero_output", "status": "UNPRICED", "reason": "no measured N schedule zero-plane path"},
            {"key": "address_binding", "status": "BUILD_EXACT_UNCALIBRATED", "reason": "expected bases are committed from the linked main-Q6 map and must match both USB START and mailbox records; service costs for this tuple/address class remain uncalibrated"},
        ],
        "address_binding": {
            "schema": "tensor64.q6-address-binding.v1",
            "status": "BUILD_EXACT_UNCALIBRATED",
            "method": "exact_build_manifest_physical24",
            "build_manifest_path": "benchmarks/n64/rsp_multipos_i4_probe/q6_build_manifest.json",
            "buffers": ["codes", "scales", "acts", "metadata", "outputs"],
            "observed_capture_fields": ["addr_codes", "addr_scales", "addr_acts", "addr_metadata", "addr_outputs"],
            "rule": "Prediction registration must bind the exact committed build-manifest tuple; both USB START and Q6M2 mailbox records must match it before scoring.",
        },
        "existing_anchor_audit": [
            {"source": "codesign/event_sim/sp_dma_phys_v1.json", "model": "codesign/event_sim/sp_dma_term.py", "usable_for": "context for 128-byte and 1-KiB SP-DMA terms in the separate rsp_dma_hide_probe command", "not_used_for": "Q6 timing; payload size overlap alone does not bind the candidate addresses, sync semantics, RSPQ queue, output-drain join, or compute body"},
            {"source": "codesign/event_sim/sp_dma_term.py", "heldout": "the composed all-DMA held-out arm misses by +6.65% due to interaction", "not_used_for": "no additive per-transfer Q6 forecast"},
            {"source": "codesign/event_sim/multi_position_v1.py", "usable_for": "analytic shared-work accounting", "not_used_for": "CPU submission, PI/SP-DMA service, busy/full behavior, and overlap"},
            {"source": "codesign/event_sim/rsp_pipe.py", "evidence": "SIM-UNVALIDATED instruction-issue model", "not_used_for": "SP-DMA or RSPQ queue service"},
        ],
        "calibration_and_heldout": {
            "must_precede_registration": True,
            "fit_cells": "Fixtures 0 and 1 at every M=1/2/4/8 and schedule A/S/N, plus separate isolated CPU, DMA-size/direction/address, and exact-compute calibration arms.",
            "calibration_fit": [
                "Measure eight-command CPU submit/dispatch/flush/wait and N output-drain path at M=1/2/4/8.",
                "Measure RDRAM-to-DMEM and DMEM-to-RDRAM service for every actual size and fixed aligned buffer class, including two-output busy/full behavior.",
                "Measure exact production-Q6 group compute with DMA held constant or separately identified; bind source/overlay hashes and CP0 boundary.",
                "Use fit fixtures and M/schedule cells that are disjoint from the predeclared held-out cells.",
            ],
            "heldout": [
                {"fixture": 2, "m": 2, "schedule": "A"},
                {"fixture": 2, "m": 4, "schedule": "S"},
                {"fixture": 3, "m": 1, "schedule": "S"},
                {"fixture": 3, "m": 8, "schedule": "A"},
                {"fixture": 3, "m": 8, "schedule": "N"},
            ],
            "score": "Freeze the model first; score held-out medians against frozen bands after captures. Do not use the candidate run to supply its own preregistration fit.",
        },
        "calibration_only_path": {
            "plan": "codesign/event_sim/q6_calibration_plan_v1.json",
            "prediction": "codesign/event_sim/q6_calibration_prediction_v1.json",
            "verifier": "benchmarks/n64/rsp_multipos_i4_probe/verify_q6_calibration.py",
            "scope": "A repeat of an existing, same-ROM measured SP-DMA anchor with its own committed falsifiable prediction; it validates the calibration path and does not register or run the production-Q6 candidate.",
            "candidate_prediction_remains": "NOT_REGISTERABLE",
        },
        "no_numeric_prediction": True,
    }


if __name__ == "__main__":
    PLAN_PATH.write_text(json.dumps(plan(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {PLAN_PATH}")
