#!/usr/bin/env python3
"""Physical-capture-calibrated hypotheses + incomplete Tick ring pricing.

A two-token instrumented cause probe is NOT a stable uninstrumented timing
baseline. Ratios transferred across those captures are sensitivity inputs only.
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAUSE = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/lever6-cause/CAUSE_SUMMARY.json")
BASE_MS = 783.774520
BASE_PI_MS = 716.360000
LIMIT = 8_357_228
STRICT = 7_597_480
MEASURED_PEAK = 7_579_584
SHARED = 883_328
EXPERT = 495_360


def tick(path):
    if not path.is_file():
        return {"available": False, "reason": "Tick replay not yet complete"}
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    meta = next((x for x in rows if x.get("label") == "SIM-UNVALIDATED"
                 and "unpriced_per_token" in x), None)
    replay = next((x for x in rows if x.get("scenario") == "ring_prefetch_fifo"
                   and "cadence_ms" in x), None)
    if not meta or not replay:
        return {"available": False, "reason": "priced two-token replay incomplete or timed out",
                "meta": meta}
    return {"available": True, "cadence_ms": replay["cadence_ms"],
            "pi_busy_pct": replay["resource_utilization_two_token_pct"].get("pi"),
            "unpriced_events_per_token": meta["unpriced_per_token"],
            "complete": False, "certified": False,
            "note": "unpriced events use diagnostic zero placeholders"}


def price():
    capture = json.loads(CAUSE.read_text())
    causes = capture["gaps_by_primary_ms"]
    total = capture["gap_total_ms"]
    ring = causes["ring_ownership_confirmed_at_sample"]
    share = ring / total
    idle = BASE_MS - BASE_PI_MS
    exposed = share * idle
    target = 750
    required = BASE_MS - target
    old = 3 * (SHARED + EXPERT)
    new = 4 * SHARED + 2 * EXPERT
    def case(fraction, added_ms):
        saved = fraction * exposed
        wall = BASE_MS - saved + added_ms
        return dict(recovered_ring_exposure_fraction=fraction,
                    extra_exposed_overhead_ms=added_ms,
                    saved_ms=round(saved, 6),
                    predicted_ms_token=round(wall, 6),
                    residual_outside_pi_ms=round(wall - BASE_PI_MS, 6),
                    pi_busy_fraction_pct=round(100 * BASE_PI_MS / wall, 6),
                    target_750_passes_if_assumptions_true=wall <= target)
    models = [case(f, overhead) for f,overhead in
              [(0,0),(.25,0),(.50,0),(.56,0),(.60,1),(.65,3),(.75,3),(1,0),(1,5)]]
    result = dict(
        evidence="CAUSE probe 126/127, and separately timed physical baseline 128 tokens; do not pool absolute gap ms",
        label="UNCERTIFIED-CONDITIONAL-TIMING",
        physical_baseline_ms_token=BASE_MS, physical_pi_occupied_ms=BASE_PI_MS,
        physical_pi_occupied_pct=100*BASE_PI_MS/BASE_MS,
        physical_idle_ms=idle,
        probe_ring_wait_ms=ring, probe_gap_total_ms=total,
        probe_ring_wait_fraction=share,
        transferred_phys_idle_ring_exposure_ms=exposed,
        minimum_required_ms=required,
        recovery_fraction_to_reach_750_without_overhead=required/exposed,
        min_wall_ms_if_all_scaled_ring_exposure_removed=BASE_MS-exposed,
        physical_pi_floor_ms=BASE_PI_MS,
        memory=dict(whole_ring3_bytes=old, split_shared4_expert2_bytes=new,
                    extra_ring_bytes=new-old, measured_peak_bytes=MEASURED_PEAK,
                    conditional_peak_bytes=MEASURED_PEAK+new-old,
                    hard_limit_bytes=LIMIT,
                    conditional_remaining_bytes=LIMIT-(MEASURED_PEAK+new-old),
                    strict_limit_bytes=STRICT,
                    strict_overage_bytes=MEASURED_PEAK+new-old-STRICT,
                    extra_whole_slot_bytes=SHARED+EXPERT,
                    extra_whole_slot_deficit_bytes=(SHARED+EXPERT)-(LIMIT-MEASURED_PEAK)),
        scenarios=models,
        tick=dict(r3e3_existing=tick(HERE.parent / "lever6/tick-ring3.jsonl"),
                  r4e2=tick(HERE / "tick-r4e2-complete.jsonl")),
        warnings=[
            "These are CONDITIONAL projections, not measured speedups.",
            "Ring 4x2 can relocate stalls into expert-slot ownership; scenarios do not predict that cost.",
            "The 128-token physical baseline and two-token cause probe have different instrumentation and context.",
            "PI busy is a software-observed occupied window, not an independent serial service floor.",
            "Tick has 22,062+ unpriced events/token including RSP attention/SP-DMA and cannot certify wall timing.",
            "RDRAM peak is a conditional +delta projection, not a measured ROM high-water."])
    (HERE / "PRICING.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: result[k] for k in
                      ["physical_baseline_ms_token", "physical_pi_occupied_pct",
                       "probe_ring_wait_ms", "transferred_phys_idle_ring_exposure_ms",
                       "recovery_fraction_to_reach_750_without_overhead", "memory", "tick"]}, indent=2))
    return result

if __name__ == "__main__":
    price()
