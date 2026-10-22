"""Exact logical SOL10 SD service gates. Timing is supplied by calibration.

Matches x5v6_sd_stage_gate.h, x5v6_chain.h and x5v6_main.c.
This module never invents an unobserved stage, gap or CPU service duration.
"""
from dataclasses import dataclass
from typing import Literal

Policy = Literal["hold", "sched"]
Hook = Literal["token_start_idle", "rsp_wait_end", "stage_begin",
               "stage_end", "fence_poll", "pass1_deadline"]


@dataclass(frozen=True)
class SDState:
    pending: bool
    held: bool
    dma_pending: bool
    failed: bool = False


@dataclass(frozen=True)
class ServiceDecision:
    action: Literal["none", "service", "force_wait"]
    reason: str


def decide_sd_service(policy: Policy, hook: Hook, s: SDState) -> ServiceDecision:
    if policy not in ("hold", "sched"):
        raise ValueError(f"unknown policy {policy}")
    if not s.pending or s.failed:
        return ServiceDecision("none", "no pending SD work or sticky failure")
    if hook == "pass1_deadline":
        return ServiceDecision("force_wait" if s.dma_pending else "service",
                               "hard layer-pass-1 deadline")
    if hook == "token_start_idle":
        return ServiceDecision("service" if not s.dma_pending else "none",
                               "initial idle SD service")
    if hook == "stage_begin":
        if policy == "sched" and s.held and not s.dma_pending:
            return ServiceDecision("service", "X5V6_SD_STAGE_CHECK gate")
        return ServiceDecision("none", "stage gate not satisfied")
    if hook == "stage_end":
        return ServiceDecision("none", "stage gate requires begin")
    if hook == "rsp_wait_end":
        if policy == "sched" and s.held and not s.dma_pending:
            return ServiceDecision("service", "w7_chain_sd_gap_ready")
        return ServiceDecision("none", "RSP hook gated on scheduled idle gap")
    if hook == "fence_poll":
        return ServiceDecision("service" if not s.dma_pending else "none",
                               "sd_service(false) poll")
    raise ValueError(f"unknown service hook {hook}")
