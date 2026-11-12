#!/usr/bin/env python3
"""Conditional idle-removal sensitivities and explicitly incomplete Tick prices.

Not a forecast or a timing certificate. Every removal fraction and overhead
is a user-visible hypothesis requiring physical evidence before enabling.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHYSICAL_BASELINE_MS = 783.774520
PHYSICAL_PI_WINDOW_MS = 716.36
ACTIVE_RDRAM_LIMIT = 8_357_228
PHYSICAL_HIGH_WATER = 7_579_584
RING_SLOT_BYTES = 1_378_688


def main():
    with (HERE / "PI_INTERVALS.csv").open() as f:
        rows = list(csv.DictReader(f))
    trace = json.loads((HERE / "PI_TIMELINE.json").read_text())
    stable = [r for r in rows if 1 <= int(r["token"]) <= 126 and r["category"] == "non_ring_transfer"]
    long_ms = sum(float(r["duration_ms"]) for r in stable if float(r["duration_ms"]) >= 1.0)
    long_fraction = long_ms / sum(float(r["duration_ms"]) for r in stable)
    baseline_idle = PHYSICAL_BASELINE_MS - PHYSICAL_PI_WINDOW_MS
    def hypothesis(recover_long_fraction, extra_unhidden_cpu_ms):
        gained = baseline_idle * long_fraction * recover_long_fraction
        return dict(long_gap_recovered_fraction=recover_long_fraction,
                    new_unhidden_cpu_ms=extra_unhidden_cpu_ms,
                    physically_unvalidated=True,
                    saved_ring_idle_ms=round(gained, 3),
                    projected_wall_ms=round(PHYSICAL_BASELINE_MS - gained + extra_unhidden_cpu_ms, 3),
                    projected_residual_pi_off_window_ms=round(baseline_idle - gained + extra_unhidden_cpu_ms, 3))
    tick = {}
    for slots in (3, 4):
        path = HERE / f"tick-ring{slots}.jsonl"
        records = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        r = next(x for x in records if x.get("scenario") == "ring_prefetch_fifo"
                 and "cadence_ms" in x)
        meta = next(x for x in records if x.get("label") == "SIM-UNVALIDATED"
                    and "unpriced_per_token" in x)
        tick[str(slots)] = dict(cadence_ms=r["cadence_ms"],
                                pi_busy_pct=r["resource_utilization_two_token_pct"]["pi"],
                                unpriced_events_per_token=meta["unpriced_per_token"],
                                complete=False, certified=False)
    results = dict(
        label="CONDITIONAL-SENSITIVITY-NOT-MEASURED",
        evidence_sources=["codesign/binding_chain_750/RESULT.md",
                          "b-7bk-edge-stamps-run2/guest_usb.log",
                          "codesign.tick_e2e.analyze_ring_prefetch"],
        physical_baseline_wall_ms=PHYSICAL_BASELINE_MS,
        physical_baseline_pi_window_ms=PHYSICAL_PI_WINDOW_MS,
        physical_baseline_non_pi_ms=round(baseline_idle, 6),
        target_wall_ms=750,
        target_idle_ms_if_pi_window_unchanged=round(750 - PHYSICAL_PI_WINDOW_MS, 6),
        minimum_required_net_wall_saving_ms=round(PHYSICAL_BASELINE_MS - 750, 6),
        observed_trace_long_gap_share=round(long_fraction, 6),
        observed_trace_stable_mean=trace["stable_mean"],
        ring_memory=dict(active_limit_B=ACTIVE_RDRAM_LIMIT, measured_high_water_B=PHYSICAL_HIGH_WATER,
                         headroom_B=ACTIVE_RDRAM_LIMIT - PHYSICAL_HIGH_WATER,
                         slot_bytes_B=RING_SLOT_BYTES,
                         extra_full_slot_deficit_B=RING_SLOT_BYTES - (ACTIVE_RDRAM_LIMIT - PHYSICAL_HIGH_WATER)),
        scenarios=[hypothesis(f, overhead) for f, overhead in
                   ((0,0),(0.25,3),(0.40,3),(0.50,3),(0.55,5),(0.65,7),(0.75,10))],
        illustrative_best_combination=hypothesis(0.55,5),
        illustrative_uncertainty_bounds=[
            hypothesis(0.25,10), hypothesis(0.75,0)],
        tick_model=tick,
        tick_four_slot_cadence_gain_ms=round(tick["3"]["cadence_ms"]-tick["4"]["cadence_ms"], 6),
        warnings=["No demonstrated causal long-gap recovery from a physical run.",
                  "Hardware PI and non-ring users not independently time-stamped in existing trace.",
                  "Simulation has 22,062 unpriced events/token and cannot certify an execution time.",
                  "Full ring4 physically unfittable under measured RAM headroom.",
                  "Sensitivity percentages and overhead costs are explicit assumptions, not observations."])
    (HERE / "SCENARIOS.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps({k:results[k] for k in
                      ("physical_baseline_non_pi_ms", "observed_trace_long_gap_share",
                       "ring_memory", "illustrative_best_combination",
                       "tick_four_slot_cadence_gain_ms")}, indent=2))


if __name__ == "__main__":
    main()
